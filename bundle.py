"""Fewest products: when one product can cover several of the customer's needs, offer that one instead of one product per need.

How it works (all in code, after every per-nutrient safety / evidence / amount check has already run):
  * contained(product)  which nutrients a product's ingredient lines name, with the listed amount.
  * covers(product)     the needs it can be offered for: the nutrients the company lists it for ("addresses"), plus nutrients it
                        contains in a meaningful amount (at least min_fraction of the reference intake in data/reference_intakes.json).  Probiotics count when present.
  * select(items)       greedy set cover over the needs that already have an allowed product: pick the product that covers the most
                        (more important first) needs, repeat, stop at `max_total` products.
A product can only be selected for a need if it ALREADY passed every check for that need, so bundling can only reduce the list."""
from __future__ import annotations

import json
import re
from pathlib import Path

from evidence import AMOUNT, MASS

IU_VITAMIN_D_MG = 0.025 * 0.001           # 1 IU of vitamin D = 0.025 mcg
IU = re.compile(r"(\d[\d,]*\.?\d*)\s*iu\b", re.I)


def load_reference(path: Path | None) -> dict[str, float]:
    """{nutrient key: smallest amount (mg) that counts as covering it = min_fraction x reference intake}"""
    if not path or not Path(path).exists():
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    frac = float(doc.get("min_fraction", 1.0))
    return {k: frac * v["amount"] * MASS[v["unit"].lower()] for k, v in doc.get("intakes", {}).items()
            if v.get("unit", "").lower() in MASS}


def alias_table(vocab: dict) -> list[tuple[re.Pattern, str]]:
    """[(pattern, nutrient key)] for every nutrient name / alias, longest first."""
    pairs = []
    for key, label in vocab["addresses"].items():
        for n in {key.replace("_", " "), label.lower(), *vocab.get("nutrient_aliases", {}).get(key, [])}:
            if len(n) > 2:
                pairs.append((n.lower(), key))
    pairs.sort(key=lambda x: -len(x[0]))
    return [(re.compile(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])"), k) for n, k in pairs]


def contained(product: dict, table: list) -> dict[str, float | None]:
    """{nutrient key: largest amount listed, in mg (None when the line has no usable amount)}"""
    out: dict[str, float | None] = {}
    for line in product.get("ingredients", []):
        low = line.lower()
        best = None
        for pat, key in table:                      # the nutrient named first in the line ("Folate (L-Methyl Folate Calcium)" is folate)
            m = pat.search(low)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), key)
        if not best:
            continue
        key = best[1]
        amounts = [float(n.replace(",", "")) * MASS[u.lower()] for n, u in AMOUNT.findall(line)]
        if key == "vitamin_d":
            amounts += [float(n.replace(",", "")) * IU_VITAMIN_D_MG for n in IU.findall(line)]
        amount = max(amounts) if amounts else None
        if key not in out or (amount or 0) > (out[key] or 0):
            out[key] = amount
    return out


def covers(product: dict, table: list, reference: dict[str, float]) -> dict[str, str]:
    """{nutrient key: 'listed' (company lists the product for it) | 'contains' (meaningful amount in the ingredient lines)}"""
    out = {k: "listed" for k in product.get("addresses", [])}
    for key, amount in contained(product, table).items():
        if key in out:
            continue
        if key == "probiotics" or (amount is not None and key in reference and amount >= reference[key]):
            out[key] = "contains"
    return out


def select(items: list[dict], max_total: int) -> list[dict]:
    """Edits the plan items in place and returns the chosen products: [{product, covers: [labels], cautions: [...]}].
    Items that no chosen product covers become 'no_product' (food advice stays)."""
    need = [it for it in items if it.get("case") == "product_option" and it["products"]]
    if not need or max_total < 1:
        return []
    weight = {it["uid"]: 1 + (len(need) - i) / len(need) for i, it in enumerate(need)}      # earlier = more important
    cand: dict[str, dict] = {}
    for it in need:
        for rank, x in enumerate(it["products"]):
            c = cand.setdefault(x["product"]["id"], {"product": x["product"], "uids": {}, "first_rank": rank, "cautions": []})
            c["uids"][it["uid"]] = x.get("kind", "listed")
            c["first_rank"] = min(c["first_rank"], rank)
            c["cautions"] += [t for t in x["cautions"] if t not in c["cautions"]]
    chosen, left = [], set(weight)
    while left and len(chosen) < max_total:
        best = max(cand.values(), key=lambda c: (sum(weight[u] for u in c["uids"] if u in left),
                                                 sum(1 for u in c["uids"] if u in left and c["uids"][u] == "listed"),
                                                 -len(c["product"]["ingredients"]), -c["first_rank"]))
        if not any(u in left for u in best["uids"]):
            break
        chosen.append(best)
        left -= set(best["uids"])
        del cand[best["product"]["id"]]
    labels = {it["uid"]: it["label"] for it in need}
    picked = {c["product"]["id"] for c in chosen}
    for it in need:
        it["products"] = [dict(x, covers=[labels[u] for u in next(c for c in chosen if c["product"]["id"] == x["product"]["id"])["uids"]])
                          for x in it["products"] if x["product"]["id"] in picked]
        if not it["products"]:
            it["case"] = "no_product"
            it["no_product_reason"] = ("to keep your list short we suggest the products above first; foods can support this "
                                       "need for now, and a pharmacist can suggest more options")
    return [{"product": c["product"], "covers": [labels[u] for u in c["uids"]], "cautions": c["cautions"]} for c in chosen]
