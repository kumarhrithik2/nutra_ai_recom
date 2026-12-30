"""The company catalogue: products + research, stored ONCE in SQLite and searched on demand.

Ingest (ingest.py -> CatalogStore.ingest_folder) reads data/catalog/products/*.md and research/*.md, validates the
tags against data/vocabulary.json, cuts the text into chunks, builds a keyword index (FTS5) and one vector per
chunk, all saved in the database. A file whose content hash is unchanged is skipped, so adding one product only
processes that one file. At assessment time only a handful of matching products / chunks are read back.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

import pdf_ingest

from llm import LLMError
from textutil import build_fts_query, chunk_text


class CatalogError(ValueError):
    pass


SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def split_front_matter(text: str) -> tuple[dict, str]:
    m = re.match(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", text, re.S)
    if not m:
        raise CatalogError("missing the '---' front-matter block at the top of the file")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise CatalogError(f"front matter is not valid YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise CatalogError("front matter must be 'key: value' lines")
    return meta, m.group(2).strip()


def _as_list(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        value = [v for v in re.split(r"[,\n]", value)]
    return [str(v).strip() for v in value if str(v).strip()]


class CatalogStore:
    def __init__(self, db_path, embedder, vocab: dict):
        db_path = Path(db_path) if str(db_path) != ":memory:" else ":memory:"
        if db_path != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder
        self.vocab = vocab
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (source TEXT PRIMARY KEY, kind TEXT NOT NULL, sha256 TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS products (id TEXT PRIMARY KEY, source TEXT NOT NULL, name TEXT NOT NULL,
                status TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
                kind TEXT NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL,
                nutrients TEXT NOT NULL DEFAULT ',', product_ids TEXT NOT NULL DEFAULT ',',
                ref TEXT NOT NULL DEFAULT '');
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, tokenize = 'porter unicode61');
            CREATE TABLE IF NOT EXISTS vectors (chunk_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        # how embeddings are sent during ingest; ingest.py overrides these from the settings
        self.embed_cfg = {"batch": 50, "batch_tokens": 10 ** 9, "pause": 0, "budget": None, "retries": 3}
        self.sleep = time.sleep
        self.progress = lambda msg: None
        if "ref" not in [r[1] for r in self.db.execute("PRAGMA table_info(chunks)")]:  # database made by an older version
            self.db.execute("ALTER TABLE chunks ADD COLUMN ref TEXT NOT NULL DEFAULT ''")

    # ------------------------------------------------------------------ validation
    def _tags(self, meta, key, allowed, errors, required=False):
        values = [v.lower() for v in _as_list(meta.get(key))]
        bad = [v for v in values if v not in allowed]
        if bad:
            errors.append(f"'{key}' has unknown value(s) {bad}; allowed: {sorted(allowed)}")
        if required and not values:
            errors.append(f"'{key}' is required")
        return values

    def _validate_product(self, meta: dict) -> dict:
        v, errors = self.vocab, []
        pid = str(meta.get("id", "")).strip()
        if not SLUG.match(pid):
            errors.append("'id' is required (lowercase letters, digits, - or _)")
        if not str(meta.get("name", "")).strip():
            errors.append("'name' is required")
        status = str(meta.get("status", "")).strip().lower()
        if status not in ("active", "discontinued"):
            errors.append("'status' must be active or discontinued")
        active = status == "active"
        price = meta.get("price_inr")
        if price is not None and not isinstance(price, (int, float)):
            errors.append("'price_inr' must be a number")
        rec = {
            "id": pid, "name": str(meta.get("name", "")).strip(), "status": status, "price_inr": price,
            "addresses": self._tags(meta, "addresses", {**v["addresses"], **v.get("product_only", {})}, errors, required=active),
            "allergens": self._tags(meta, "allergens", v["allergens"], errors),
            "diet_suitable": self._tags(meta, "diet_suitable", v["diets"], errors,
                                        required=active and not meta.get("diet_unknown")),
            "diet_unknown": bool(meta.get("diet_unknown")), "diet_conditional": bool(meta.get("diet_conditional")), "allergens_unknown": bool(meta.get("allergens_unknown")),
            "caution_conditions": self._tags(meta, "caution_conditions", v["conditions"], errors),
            "contraindicated_with": self._tags(meta, "contraindicated_with", v["conditions"], errors),
            "interacts_with": self._tags(meta, "interacts_with", v["interactions"], errors),
            "min_age": meta.get("min_age", 18),
            "medicine_caution": bool(meta.get("medicine_caution", False)),
            "ingredients": _as_list(meta.get("ingredients")),
            "benefits": _as_list(meta.get("benefits")),
            "intended_use": str(meta.get("intended_use", "")).strip(),
            "serving": str(meta.get("serving", "")).strip(),
        }
        if not isinstance(rec["min_age"], int) or not 0 <= rec["min_age"] <= 120:
            errors.append("'min_age' must be a whole number")
        if active and not rec["ingredients"]:
            errors.append("'ingredients' is required for an active product")
        if active and not rec["intended_use"]:
            errors.append("'intended_use' is required for an active product")
        if errors:
            raise CatalogError("; ".join(errors))
        return rec

    def _validate_research(self, meta: dict) -> dict:
        errors = []
        title = str(meta.get("title", "")).strip()
        if not title:
            errors.append("'title' is required")
        nutrients = self._tags(meta, "nutrients", self.vocab["addresses"], errors)
        products = [p.lower() for p in _as_list(meta.get("products"))]
        if not nutrients and not products:
            errors.append("give at least one of 'nutrients' or 'products'")
        if errors:
            raise CatalogError("; ".join(errors))
        return {"title": title, "nutrients": nutrients, "products": products}

    # ------------------------------------------------------------------ ingest
    def _drop_source(self, source: str):
        ids = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE source = ?", (source,))]
        for i in ids:
            self.db.execute("DELETE FROM chunks_fts WHERE rowid = ?", (i,))
            self.db.execute("DELETE FROM vectors WHERE chunk_id = ?", (i,))
        self.db.execute("DELETE FROM chunks WHERE source = ?", (source,))
        self.db.execute("DELETE FROM products WHERE source = ?", (source,))
        self.db.execute("DELETE FROM documents WHERE source = ?", (source,))

    def _add_chunk(self, source, kind, heading, text, nutrients, product_ids, ref=""):
        cur = self.db.execute(
            "INSERT INTO chunks (source, kind, heading, text, nutrients, product_ids, ref) VALUES (?,?,?,?,?,?,?)",
            (source, kind, heading, text, "," + ",".join(nutrients) + ",", "," + ",".join(product_ids) + ",", ref))
        self.db.execute("INSERT INTO chunks_fts (rowid, text, heading) VALUES (?,?,?)", (cur.lastrowid, text, heading))

    def _store_document(self, source, kind, sha, rec, body) -> int:
        with self.db:
            self._drop_source(source)
            self.db.execute("INSERT INTO documents VALUES (?,?,?)", (source, kind, sha))
            count = 0
            if kind == "product":
                self.db.execute("INSERT INTO products VALUES (?,?,?,?,?)",
                                (rec["id"], source, rec["name"], rec["status"], json.dumps(rec)))
                if rec["status"] == "active":  # discontinued products are kept but never searchable
                    overview = (f"{rec['name']}. Intended use: {rec['intended_use']}. "
                                f"Benefits: {'; '.join(rec['benefits'])}. Ingredients: {'; '.join(rec['ingredients'])}.")
                    self._add_chunk(source, "product", "Overview", overview, rec["addresses"], [rec["id"]])
                    count += 1
                    for heading, text in chunk_text(body):
                        k = "research" if heading.lower().startswith("research") else "product"
                        self._add_chunk(source, k, heading, f"{rec['name']} - {text}", rec["addresses"], [rec["id"]])
                        count += 1
            else:
                for heading, text in chunk_text(body):
                    self._add_chunk(source, "research", f"{rec['title']} > {heading}", text,
                                    rec["nutrients"], rec["products"])
                    count += 1
        return count

    def _store_pdf(self, source, sha, chunks) -> int:
        with self.db:
            self._drop_source(source)
            self.db.execute("INSERT INTO documents VALUES (?,?,?)", (source, "research", sha))
            for c in chunks:
                self._add_chunk(source, "research", c["heading"], c["text"], c["nutrients"], [], c["ref"])
        return len(chunks)

    # ---- embedding with rate limits: small groups, pauses, a daily budget, resumable
    @staticmethod
    def _today() -> str:
        return datetime.now(timezone(timedelta(hours=-8))).date().isoformat()   # Google's daily quota resets at midnight Pacific

    def embeddings_used_today(self) -> int:
        r = self.db.execute("SELECT value FROM meta WHERE key = 'embed_usage'").fetchone()
        day, _, n = (r["value"] if r else "").partition("|")
        return int(n) if day == self._today() and n.isdigit() else 0

    def _spend(self, n: int):
        with self.db:
            self.db.execute("INSERT INTO meta VALUES ('embed_usage', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                            (f"{self._today()}|{self.embeddings_used_today() + n}",))

    def pending_embeddings(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id "
                               "WHERE v.chunk_id IS NULL").fetchone()[0]

    def _embed_missing(self) -> dict:
        """Embed every chunk that has no vector for the CURRENT embedding model, in small groups.
        Each group is saved as soon as it succeeds, so an interrupted or rate-limited run loses nothing and the next
        run continues with the chunks that are still missing. Returns {'embedded', 'remaining', 'stopped'}."""
        cfg = self.embed_cfg
        if self.embedder.name == "none":          # embeddings switched off: nothing to do, existing vectors are left alone
            return {"embedded": 0, "remaining": 0, "stopped": ""}
        with self.db:
            self.db.execute("DELETE FROM vectors WHERE model != ?", (self.embedder.name,))
        rows = self.db.execute(
            "SELECT c.id, c.heading, c.text FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id "
            "WHERE v.chunk_id IS NULL ORDER BY (c.kind = 'research'), c.id").fetchall()   # product chunks first
        done, stopped = 0, ""
        groups, cur, tokens = [], [], 0
        for r in rows:
            t = len(r["text"]) // 3 + 10
            if cur and (len(cur) >= cfg["batch"] or tokens + t > cfg["batch_tokens"]):
                groups.append(cur)
                cur, tokens = [], 0
            cur.append(r)
            tokens += t
        if cur:
            groups.append(cur)
        for gi, group in enumerate(groups, 1):
            if cfg["budget"] is not None:
                left = cfg["budget"] - self.embeddings_used_today()
                if left < len(group):
                    stopped = (f"daily embedding budget ({cfg['budget']}) reached; the rest continues the next time you run "
                               "ingest.py (the daily quota resets at midnight Pacific time, about 1:30 pm India time)")
                    break
            texts = [f"{r['heading']}: {r['text']}" for r in group]
            for attempt in range(cfg["retries"] + 1):
                try:
                    vectors = self.embedder.embed(texts, "document")
                    break
                except LLMError as exc:
                    if exc.status == 429 and attempt < cfg["retries"]:
                        wait = max(cfg["pause"], 1) * (attempt + 1)
                        self.progress(f"  rate limit (HTTP 429): waiting {wait}s, then retrying this group ({attempt + 1}/{cfg['retries']})")
                        self.sleep(wait)
                        continue
                    stopped = (f"{exc} - progress is saved; run ingest.py again later to continue"
                               if exc.status != 429 else
                               "quota still exceeded after waiting - progress is saved; run ingest.py again later (or tomorrow if the daily quota is used up)")
                    vectors = None
                    break
            if vectors is None:
                break
            with self.db:
                self.db.executemany("INSERT INTO vectors VALUES (?,?,?)",
                                    [(r["id"], self.embedder.name, np.asarray(v, dtype=np.float32).tobytes())
                                     for r, v in zip(group, vectors)])
            self._spend(len(group))
            done += len(group)
            self.progress(f"  embedded {done}/{len(rows)} chunks (group {gi}/{len(groups)})")
            if gi < len(groups) and cfg["pause"]:
                self.progress(f"  waiting {cfg['pause']}s before the next group (rate limit)...")
                self.sleep(cfg["pause"])
        return {"embedded": done, "remaining": len(rows) - done, "stopped": stopped}

    # ---- do the embedding somewhere else (another key / machine), then import the result
    @staticmethod
    def _embed_key(heading: str, text: str) -> str:
        return hashlib.sha256(f"{heading}: {text}".encode("utf-8")).hexdigest()[:24]

    def export_pending(self, path) -> int:
        """Write the chunks that still need a vector to a JSONL file: {"key", "text"}. The text is exactly what is embedded."""
        rows = self.db.execute("SELECT c.heading, c.text FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id "
                               "WHERE v.chunk_id IS NULL").fetchall()
        seen, n = set(), 0
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                k = self._embed_key(r["heading"], r["text"])
                if k not in seen:
                    seen.add(k)
                    f.write(json.dumps({"key": k, "text": f"{r['heading']}: {r['text']}"}, ensure_ascii=False) + "\n")
                    n += 1
        return n

    def import_vectors(self, path) -> dict:
        """Read {"key", "vec", "model"} lines made by embed_file.py (or any tool producing the same model and size)."""
        vecs = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("model") != self.embedder.name:
                raise CatalogError(f"these vectors were made with '{row.get('model')}' but this app uses '{self.embedder.name}' "
                                   "(set EMBED_MODEL / EMBED_DIMS in .env to match, or embed again)")
            vecs[row["key"]] = np.asarray(row["vec"], dtype=np.float32)
        bad = [k for k, v in vecs.items() if v.shape[0] != getattr(self.embedder, "dims", v.shape[0])]
        if bad:
            raise CatalogError(f"{len(bad)} vector(s) have the wrong length")
        rows = self.db.execute("SELECT c.id, c.heading, c.text FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id "
                               "WHERE v.chunk_id IS NULL").fetchall()
        used = 0
        with self.db:
            for r in rows:
                v = vecs.get(self._embed_key(r["heading"], r["text"]))
                if v is not None:
                    n = float(np.linalg.norm(v)) or 1.0
                    self.db.execute("INSERT INTO vectors VALUES (?,?,?)", (r["id"], self.embedder.name, (v / n).tobytes()))
                    used += 1
        return {"imported": used, "remaining": len(rows) - used, "unused_in_file": len(vecs) - len({
            self._embed_key(r["heading"], r["text"]) for r in rows if self._embed_key(r["heading"], r["text"]) in vecs})}

    def embed_pending(self) -> dict:
        """Public entry used by ingest.py after all documents / table rows are loaded."""
        return self._embed_missing()

    def ingest_folder(self, root: Path, embed: bool = True) -> dict:
        root = Path(root)
        report = {"added": {}, "unchanged": [], "removed": [], "errors": {}, "warnings": {}, "embedded": 0}
        files = [(p, "product") for p in sorted((root / "products").glob("*.md"))] + \
                [(p, "research") for p in sorted((root / "research").glob("*.md"))]
        seen, changed = set(), False
        for path in sorted((root / "pdfs").glob("*.pdf")):          # research guides: text is extracted once
            source = f"pdfs/{path.name}"
            seen.add(source)
            try:
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                row = self.db.execute("SELECT sha256 FROM documents WHERE source = ?", (source,)).fetchone()
                if row and row["sha256"] == sha:
                    report["unchanged"].append(source)
                    continue
                report["added"][source] = self._store_pdf(source, sha, pdf_ingest.build_chunks(path, self.vocab))
                changed = True
            except (pdf_ingest.PdfError, OSError) as exc:
                report["errors"][source] = str(exc)
        for path, kind in files:
            source = f"{'products' if kind == 'product' else 'research'}/{path.name}"
            seen.add(source)
            try:
                text = path.read_text(encoding="utf-8")
                sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                row = self.db.execute("SELECT sha256 FROM documents WHERE source = ?", (source,)).fetchone()
                if row and row["sha256"] == sha:
                    report["unchanged"].append(source)
                    continue
                meta, body = split_front_matter(text)
                if kind == "product":
                    rec = self._validate_product(meta)
                    owner = self.db.execute("SELECT source FROM products WHERE id = ?", (rec["id"],)).fetchone()
                    if owner and owner["source"] != source:
                        raise CatalogError(f"product id '{rec['id']}' is already used by {owner['source']}")
                else:
                    rec = self._validate_research(meta)
                report["added"][source] = self._store_document(source, kind, sha, rec, body)
                changed = True
            except CatalogError as exc:
                report["errors"][source] = str(exc)  # the previous version (if any) stays in place
        for r in self.db.execute("SELECT source FROM documents WHERE source NOT LIKE 'table/%'").fetchall():
            if r["source"] not in seen:
                with self.db:
                    self._drop_source(r["source"])
                report["removed"].append(r["source"])
                changed = True
        # research that points at products we do not have yet is only a warning
        known = {r["id"] for r in self.db.execute("SELECT id FROM products")}
        for r in self.db.execute("SELECT DISTINCT source, product_ids FROM chunks WHERE kind = 'research'"):
            missing = [p for p in r["product_ids"].strip(",").split(",") if p and p not in known]
            if missing:
                report["warnings"][r["source"]] = f"refers to unknown product id(s) {missing}"
        if embed:
            e = self._embed_missing()
            report["embedded"] = e["embedded"]
            if e["stopped"]:
                report["errors"]["(embeddings)"] = e["stopped"] + " - keyword search still works meanwhile"
        if changed:
            with self.db:
                self.db.execute("INSERT INTO meta VALUES ('version', '1') ON CONFLICT(key) DO UPDATE "
                                "SET value = CAST(value AS INTEGER) + 1")
        return report

    def ingest_rows(self, rows: list[dict], *, full_sync: bool = True, embed: bool = True) -> dict:
        """Load products from database-table rows (dicts). Same checks as product files; unchanged rows are skipped.
        full_sync: table products missing from `rows` are removed."""
        from product_table import row_to_meta
        report = {"added": {}, "unchanged": [], "removed": [], "errors": {}, "warnings": {}, "embedded": 0}
        seen, changed = set(), False
        for i, row in enumerate(rows, 1):
            label = f"row {i}"
            try:
                meta = row_to_meta(row, self.vocab)
                rec = self._validate_product(meta)
                label = rec["id"]
                source = f"table/{rec['id']}"
                if source in seen:
                    raise CatalogError("duplicate product id in the table")
                seen.add(source)
                owner = self.db.execute("SELECT source FROM products WHERE id = ?", (rec["id"],)).fetchone()
                if owner and owner["source"] != source:
                    raise CatalogError(f"product id '{rec['id']}' is already used by {owner['source']}")
                sha = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
                have = self.db.execute("SELECT sha256 FROM documents WHERE source = ?", (source,)).fetchone()
                if have and have["sha256"] == sha:
                    report["unchanged"].append(source)
                    continue
                body = f"## Description\n{rec['intended_use']}" if rec["intended_use"] else ""
                report["added"][source] = self._store_document(source, "product", sha, rec, body)
                changed = True
            except CatalogError as exc:
                try:
                    pid = row_to_meta(row, self.vocab)["id"]
                except Exception:  # noqa: BLE001 - only used to find the id for the error label
                    pid = ""
                report["errors"][pid or label] = str(exc)
                seen.add(f"table/{pid}")  # keep the previous version of a broken row
        if full_sync:
            for r in self.db.execute("SELECT source FROM documents WHERE source LIKE 'table/%'").fetchall():
                if r["source"] not in seen:
                    with self.db:
                        self._drop_source(r["source"])
                    report["removed"].append(r["source"])
                    changed = True
        if embed:
            e = self._embed_missing()
            report["embedded"] = e["embedded"]
            if e["stopped"]:
                report["errors"]["(embeddings)"] = e["stopped"] + " - keyword search still works meanwhile"
        if changed:
            with self.db:
                self.db.execute("INSERT INTO meta VALUES ('version', '1') ON CONFLICT(key) DO UPDATE "
                                "SET value = CAST(value AS INTEGER) + 1")
        return report

    def nutrient_coverage(self) -> set[str]:
        """Nutrient keys that our research guides (PDF / notes) actually cover."""
        out: set[str] = set()
        for r in self.db.execute("SELECT DISTINCT nutrients FROM chunks WHERE kind = 'research'"):
            out |= {x for x in r["nutrients"].split(",") if x}
        return out

    # ------------------------------------------------------------------ reading
    def catalog_version(self) -> int:
        r = self.db.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
        return int(r["value"]) if r else 0

    def stats(self) -> dict:
        q = lambda s: self.db.execute(s).fetchone()[0]
        return {"products": q("SELECT COUNT(*) FROM products WHERE status = 'active'"),
                "discontinued": q("SELECT COUNT(*) FROM products WHERE status != 'active'"),
                "chunks": q("SELECT COUNT(*) FROM chunks"), "vectors": q("SELECT COUNT(*) FROM vectors"),
                "version": self.catalog_version()}

    def all_active_products(self) -> list[dict]:
        return [json.loads(r["data"]) for r in
                self.db.execute("SELECT data FROM products WHERE status = 'active' ORDER BY id")]

    def get_products(self, ids: list[str]) -> list[dict]:
        by_id = {p["id"]: p for p in self.all_active_products()}
        return [by_id[i] for i in ids if i in by_id]

    def products_addressing(self, tag: str) -> list[dict]:
        return [p for p in self.all_active_products() if tag in p["addresses"]]

    def known_product_names(self) -> list[str]:
        return [r["name"] for r in self.db.execute("SELECT name FROM products")]

    def _scope_sql(self, kinds, nutrients, product_ids):
        sql, params = "", []
        if kinds:
            sql += f" AND c.kind IN ({','.join('?' * len(kinds))})"
            params += list(kinds)
        scope = [("c.nutrients", n) for n in (nutrients or [])] + [("c.product_ids", p) for p in (product_ids or [])]
        if scope:
            sql += " AND (" + " OR ".join(f"{col} LIKE ?" for col, _ in scope) + ")"
            params += [f"%,{val},%" for _, val in scope]
        return sql, params

    def search_chunks(self, query: str, k: int = 4, *, kinds=None, nutrients=None, product_ids=None) -> list[dict]:
        """Hybrid search: keyword rank (BM25) + meaning rank (vector cosine), merged with reciprocal-rank fusion.
        nutrients / product_ids narrow the search (a chunk matching ANY of them qualifies)."""
        scope_sql, scope_params = self._scope_sql(kinds, nutrients, product_ids)
        fts_rank: dict[int, int] = {}
        q = build_fts_query(query)
        if q:
            rows = self.db.execute(
                f"SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid WHERE chunks_fts MATCH ?{scope_sql} "
                "ORDER BY bm25(chunks_fts, 1.0, 3.0) LIMIT 30", [q, *scope_params]).fetchall()
            fts_rank = {r["id"]: i for i, r in enumerate(rows)}
        cos: dict[int, float] = {}
        vec_rank: dict[int, int] = {}
        try:
            rows = self.db.execute(
                f"SELECT c.id, v.vec FROM chunks c JOIN vectors v ON v.chunk_id = c.id WHERE v.model = ?{scope_sql}",
                [self.embedder.name, *scope_params]).fetchall()
            if rows and query.strip():
                qv = np.asarray(self.embedder.embed([query], "query")[0], dtype=np.float32)
                self._spend(1)
                mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
                sims = mat @ qv
                order = np.argsort(-sims)[:30]
                cos = {rows[i]["id"]: float(sims[i]) for i in range(len(rows))}
                vec_rank = {rows[i]["id"]: rank for rank, i in enumerate(order)}
        except LLMError:
            pass  # embeddings unavailable right now: keyword results only
        scores = {}
        for cid in set(fts_rank) | set(vec_rank):
            scores[cid] = (1 / (60 + fts_rank[cid]) if cid in fts_rank else 0) + \
                          (1 / (60 + vec_rank[cid]) if cid in vec_rank else 0)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        out = []
        for cid in top:
            r = self.db.execute("SELECT * FROM chunks WHERE id = ?", (cid,)).fetchone()
            out.append({"chunk_id": cid, "source": r["source"], "kind": r["kind"], "heading": r["heading"],
                        "text": r["text"], "ref": r["ref"], "nutrients": [x for x in r["nutrients"].split(",") if x],
                        "product_ids": [x for x in r["product_ids"].split(",") if x],
                        "score": scores[cid], "fts_rank": fts_rank.get(cid), "cosine": cos.get(cid)})
        return out

    def search_products_by_goal(self, goal: str, k: int, min_similarity: float) -> list[dict]:
        """Products whose text matches the customer's own words (keyword hit, or meaning similarity)."""
        active = {p["id"]: p for p in self.all_active_products()}
        found: list[str] = []
        for hit in self.search_chunks(goal, k=20):
            relevant = hit["fts_rank"] is not None or (
                self.embedder.semantic and hit["cosine"] is not None and hit["cosine"] >= min_similarity)
            if not relevant:
                continue
            for pid in hit["product_ids"]:
                if pid in active and pid not in found:
                    found.append(pid)
        return [active[i] for i in found[:k]]
