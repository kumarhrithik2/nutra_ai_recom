"""Product rows from your database table -> the product record the app uses.

Export the table (or query it) to CSV / JSON and point PRODUCTS_TABLE at it; or pass the rows straight to
CatalogStore.ingest_rows(rows).  Column names are matched flexibly (see ALIASES), list columns may be separated by
; , or |, and tags are normalised ("Vitamin D3" / "vitamin-d" -> vitamin_d via vocabulary.json nutrient_aliases)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ALIASES = {
    "id": ["id", "product_id", "standardized_product_id", "sku", "code"],
    "name": ["name", "product_name", "product_brand_name", "title"],
    "status": ["status", "active", "is_active"],
    "price_inr": ["price_inr", "price", "mrp"],
    "serving": ["serving", "dosage_form", "serving_size", "how_to_take"],
    "addresses": ["addresses", "nutrients", "nutrient", "key_nutrients", "category"],
    "ingredients": ["ingredients", "ingredient", "composition"],
    "benefits": ["benefits", "claims"],
    "intended_use": ["intended_use", "use", "indication", "description"],
    "allergens": ["allergens", "allergen"],
    "diet_suitable": ["diet_suitable", "diet", "suitable_for", "diet_type", "dietry_classification", "dietary_classification",
                      "diet_classification", "dietary_class"],
    "min_age": ["min_age", "minimum_age", "age_min"],
    "caution_conditions": ["caution_conditions", "caution", "use_with_caution"],
    "contraindicated_with": ["contraindicated_with", "contraindications", "avoid_in"],
    "interacts_with": ["interacts_with", "interactions"],
    "medicine_caution": ["medicine_caution", "medicine_warning"],
}
TRUE = {"1", "true", "yes", "y", "active", "available", "in_stock"}


def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")


def _tag(v: str, aliases: dict) -> str:
    t = re.sub(r"[\s\-/]+", "_", str(v).strip().lower()).strip("_")
    return aliases.get(t, t)


COND = {"hypertension": "blood_pressure", "high_blood_pressure": "blood_pressure", "bp": "blood_pressure",
        "hypothyroidism": "thyroid", "hyperthyroidism": "thyroid", "diabetes_mellitus": "diabetes", "type_2_diabetes": "diabetes",
        "pregnancy": "pregnancy_breastfeeding", "breastfeeding": "pregnancy_breastfeeding", "lactation": "pregnancy_breastfeeding",
        "pregnant": "pregnancy_breastfeeding", "heart_disease": "heart", "kidney_disease": "kidney", "liver_disease": "liver",
        "thyroid_disease": "thyroid", "blood_thinner": "blood_thinners", "anticoagulants": "blood_thinners"}


def _cond(v: str) -> str:
    t = _tag(v, {})
    return COND.get(t, t)


def _split(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in re.split(r"[;,|\n]", str(v)) if x.strip()]


def parse_diet(text) -> tuple[list[str], bool, bool]:
    """Read a diet classification such as 'Veg / Vegan', 'Likely Non-Veg (Conditional)' or 'Likely Non-Veg / Veg (Conditional)'.
    -> (diets the product is suitable for, conditional?, recognised?).  Conservative: 'Likely Non-Veg' means non-vegetarian only;
    'Non-Veg / Veg (Conditional)' means non-vegetarian for sure and vegetarian only if the source is confirmed (conditional)."""
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z/ ]", " ", str(text or "").lower())).strip()
    non = bool(re.search(r"\bnon ?veg", t))
    if "vegan" in t and not non:
        return ["vegan"], False, True
    if non and re.search(r"\bnon ?veg\w*\s*/\s*veg", t):
        return ["non_vegetarian"], True, True
    if non:
        return ["non_vegetarian"], False, True
    if "eggetarian" in t:
        return ["eggetarian"], False, True
    if "vegetarian" in t or re.search(r"\bveg\b", t):
        return ["vegetarian"], False, True
    return [], False, False


def _restrictiveness(text) -> int:
    diets, conditional, ok = parse_diet(text)
    if not ok:
        return -1
    return {"non_vegetarian": 1 if conditional else 0, "eggetarian": 2, "vegetarian": 3, "vegan": 4}[diets[0]]


def row_to_meta(row: dict, vocab: dict) -> dict:
    """Map one table row to the front-matter-style dict that CatalogStore validates."""
    low = {_norm_key(k): v for k, v in row.items()}
    get = lambda f: next((low[a] for a in ALIASES[f] if a in low and low[a] not in (None, "")), None)
    aliases = {}
    names_by_key = dict(vocab.get("nutrient_aliases", {}))
    names_by_key.update({k: x["aliases"] for k, x in vocab.get("product_only", {}).items()})
    for key, names in names_by_key.items():   # vocab maps key -> [aliases]; invert it
        aliases[key] = key
        for n in names:
            aliases[re.sub(r"[\s\-/]+", "_", n.strip().lower()).strip("_")] = key
    status = get("status")
    if status is not None:
        s = str(status).strip().lower()
        status = "active" if s in TRUE else ("discontinued" if s in {"0", "false", "no", "n", "inactive", "discontinued"} else s)
    meta = {"id": _tag(get("id") or "", {}).replace("_", "-") if get("id") else "", "name": get("name") or "",
            "status": status or "active", "serving": get("serving") or "", "intended_use": get("intended_use") or "",
            "ingredients": _split(get("ingredients")), "benefits": _split(get("benefits"))}
    price = get("price_inr")
    if price is not None:
        try:
            meta["price_inr"] = float(re.sub(r"[^0-9.]", "", str(price)))
        except ValueError:
            meta["price_inr"] = price  # validation reports it
    meta["addresses"] = list(dict.fromkeys(_tag(x, aliases) for x in _split(get("addresses"))))
    for f in ("allergens", "caution_conditions", "contraindicated_with", "interacts_with"):
        meta[f] = [_cond(x) for x in _split(get(f)) if _tag(x, {}) not in ("none", "na", "n_a")]
    diets, meta["diet_conditional"], recognised = parse_diet(get("diet_suitable"))
    meta["diet_suitable"] = diets if recognised else [_tag(x, {}) for x in _split(get("diet_suitable"))]
    age = get("min_age")
    if age is not None:
        try:
            meta["min_age"] = int(float(age))
        except ValueError:
            meta["min_age"] = age
    mc = get("medicine_caution")
    meta["medicine_caution"] = str(mc).strip().lower() in TRUE if mc is not None else False
    # a vegan product is also fine for vegetarians / eggetarians / non-vegetarians
    spread = {"vegan": ["vegan", "vegetarian", "eggetarian", "non_vegetarian"],
              "vegetarian": ["vegetarian", "eggetarian", "non_vegetarian"], "eggetarian": ["eggetarian", "non_vegetarian"]}
    d = []
    for x in meta["diet_suitable"]:
        d += spread.get(x, [x])
    meta["diet_suitable"] = list(dict.fromkeys(d))
    # an empty column means "we do not know", which is NOT the same as "no allergens" / "suits everyone"
    meta["diet_unknown"] = not meta["diet_suitable"]
    meta["allergens_unknown"] = get("allergens") is None
    return meta


def _col(row: dict, field: str):
    """The actual column name this row uses for a field (None if it has none)."""
    low = {_norm_key(k): k for k in row}
    return next((low[a] for a in ALIASES[field] if a in low), None)


def _uniq(values) -> list[str]:
    seen, out = set(), []
    for v in values:
        if v.strip() and v.strip().lower() not in seen:
            seen.add(v.strip().lower())
            out.append(v.strip())
    return out


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "", re.sub(r"\bgm\b", "g", s.lower()))


def prepare(rows: list[dict], safety_rows: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Turn the raw table into one row per product.  -> (rows, warnings {product id: text}).

    * Your table has one row per product AND disease, so the same Standardized_Product_ID repeats.  Those rows are merged:
      nutrients and diseases are combined; if the ingredient lines or names differ between the rows, the longest ingredient
      list is used and a warning is returned so you can correct the table.
    * safety_rows (data/product_safety.csv, optional) adds the pharmacist-maintained columns (allergens, diet_suitable,
      min_age, caution_conditions, contraindicated_with, interacts_with, medicine_caution, nutrients) by product id.
      A blank cell stays "unknown"; it never means "none"."""
    warnings: dict[str, str] = {}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        col = _col(r, "id")
        pid = _tag(r.get(col) or "", {}).replace("_", "-") if col else ""
        groups.setdefault(pid or f"(row {len(groups) + 1})", []).append(r)
    out = []
    for pid, grp in groups.items():
        merged = dict(grp[0])
        if len(grp) > 1:
            ing_col, nut_col, name_col = _col(merged, "ingredients"), _col(merged, "addresses"), _col(merged, "name")
            lists = [_split(g.get(ing_col)) for g in grp] if ing_col else []
            if lists:
                best = max(lists, key=len)
                merged[ing_col] = "; ".join(best)
                variants = {frozenset(_compact(x) for x in l) for l in lists}
                if len(variants) > 1:
                    common = set.intersection(*[set(v) for v in variants])
                    odd = [x for l in lists for x in l if _compact(x) not in common]
                    warnings[pid] = ("ingredient lines differ between rows (" + " / ".join(_uniq(odd))[:200] +
                                     "); the longest list is used. Please correct the table.")
            if nut_col:
                merged[nut_col] = "; ".join(_uniq(v for g in grp for v in _split(g.get(nut_col))))
            diet_col = _col(merged, "diet_suitable")
            diets = _uniq(g.get(diet_col, "") for g in grp) if diet_col else []
            if len(diets) > 1:
                merged[diet_col] = min(diets, key=_restrictiveness)
                warnings[pid] = (warnings.get(pid, "") + f" Diet classification differs between rows: {' / '.join(diets)[:150]}; "
                                 "the most restrictive is used.").strip()
            names = _uniq(g.get(name_col, "") for g in grp) if name_col else []
            if len({_compact(n) for n in names}) > 1:
                warnings[pid] = (warnings.get(pid, "") + f" Product names differ between rows: {' / '.join(names)[:200]}; the first is used.").strip()
        dis_col = next((k for k in merged if _norm_key(k) in ("disease", "diseases")), None)
        if dis_col and not _col(merged, "intended_use"):
            diseases = _uniq(v for g in grp for v in re.split(r"[;|\n]", str(g.get(dis_col) or "")))
            if diseases:
                merged["intended_use"] = "Listed by NutraAI under: " + "; ".join(diseases)
        out.append(merged)
    if safety_rows:
        by_id = {}
        for s in safety_rows:
            sid = _tag(next((s[k] for k in s if _norm_key(k) in ("id", "product_id", "standardized_product_id") and s[k]), ""), {}).replace("_", "-")
            if sid:
                by_id[sid] = s
        known = set()
        for m in out:
            col = _col(m, "id")
            pid = _tag(m.get(col) or "", {}).replace("_", "-") if col else ""
            s = by_id.get(pid)
            if not s:
                continue
            known.add(pid)
            for k, v in s.items():
                nk = _norm_key(k)
                if nk in ("id", "product_id", "standardized_product_id", "review_note") or not str(v or "").strip():
                    continue
                if _col(m, "diet_suitable") and str(m.get(_col(m, "diet_suitable")) or "").strip() and nk in ALIASES["diet_suitable"]:
                    continue                       # the product table's own diet classification wins over the sidecar
                if nk in ("nutrients", "nutrient"):
                    nut = _col(m, "addresses")
                    if nut:
                        m.pop(nut, None)
                m[k] = v
        missing = sorted(set(by_id) - known)
        if missing:
            warnings["(product_safety.csv)"] = "these ids are not in the product table: " + ", ".join(missing)
    return out, warnings


def load_rows(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["products"] if isinstance(data, dict) else data
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
