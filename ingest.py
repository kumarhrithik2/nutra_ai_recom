"""Load (or refresh) the company catalogue.  Run:  python ingest.py

Run it once at the start and again whenever products or research files are added, edited or removed.
Only changed files are re-processed; deleted files are forgotten; broken files are reported and skipped
(the previous version of that file, if any, stays in place)."""
import json
import sys

from config import get_settings
from embeddings import make_embedder
from store import CatalogStore


def main() -> int:
    args = sys.argv[1:]
    s = get_settings()
    vocab = json.loads(s.vocab_path.read_text(encoding="utf-8"))
    store = CatalogStore(s.db_path, make_embedder(s), vocab)
    store.embed_cfg.update(batch=s.embed_batch_size, batch_tokens=s.embed_batch_tokens, pause=s.embed_pause_seconds if s.embed_provider == "gemini" else 0,
                           budget=s.embed_daily_budget if s.embed_provider == "gemini" else None)
    store.progress = lambda msg: print(msg, flush=True)
    export_to = args[args.index("--export") + 1] if "--export" in args else None
    if "--import" in args:                                  # vectors made elsewhere (see embed_file.py)
        r = store.import_vectors(args[args.index("--import") + 1])
        print(f"Imported {r['imported']} vector(s); {r['remaining']} chunk(s) still have none. Catalogue: {store.stats()}")
        return 0
    r = store.ingest_folder(s.catalog_dir, embed=False)   # read + split the documents first; embed once at the end
    if s.products_table_path.exists():
        import product_table
        safety_rows = product_table.load_rows(s.product_safety_path) if s.product_safety_path.exists() else None
        table_rows, table_warnings = product_table.prepare(product_table.load_rows(s.products_table_path), safety_rows)
        t = store.ingest_rows(table_rows, embed=False)
        t["warnings"].update(table_warnings)
        for k in ("added", "unchanged", "removed", "errors", "warnings"):
            if isinstance(r[k], dict):
                r[k].update(t[k])
            else:
                r[k] += t[k]
        r["embedded"] += t["embedded"]
    else:
        print(f"  (no product table at {s.products_table_path}; set PRODUCTS_TABLE to load products from your database export)")
    for name, n in r["added"].items():
        print(f"  added/updated  {name}  ({n} chunks)")
    for name in r["unchanged"]:
        print(f"  unchanged      {name}")
    for name in r["removed"]:
        print(f"  removed        {name}")
    for name, w in r["warnings"].items():
        print(f"  WARNING        {name}: {w}")
    for name, e in r["errors"].items():
        print(f"  ERROR          {name}: {e}")
    if export_to:
        print(f"Wrote {store.export_pending(export_to)} chunk(s) to {export_to}. Embed them elsewhere with: python embed_file.py {export_to} vectors.jsonl")
        return 0
    if s.embed_provider == "none":
        print("\nEmbeddings are off (EMBED_PROVIDER=none): search uses keyword ranking only. Nothing is sent to any API.")
    todo = store.pending_embeddings() if s.embed_provider != "none" else 0
    if todo and s.embed_provider == "gemini":
        print(f"\nEmbedding {todo} chunk(s) in groups of {s.embed_batch_size} with a {s.embed_pause_seconds}s pause "
              f"(saved after every group; you can stop with Ctrl+C and run again). Used today: {store.embeddings_used_today()}/{s.embed_daily_budget}.")
    try:
        e = store.embed_pending()
    except KeyboardInterrupt:
        print("\nStopped. Everything embedded so far is saved; run ingest.py again to continue.")
        return 1
    if e["stopped"]:
        r["errors"]["(embeddings)"] = e["stopped"]
        print(f"  PAUSED  {e['stopped']}")
    print(f"Embedded {e['embedded']} chunk(s) now, {e['remaining']} still waiting. Catalogue now: {store.stats()}")
    if e["remaining"]:
        print("Assessments already work (keyword search); meaning-based search improves as the rest is embedded.")
    return 1 if [k for k in r["errors"] if k != "(embeddings)"] else 0


if __name__ == "__main__":
    sys.exit(main())
