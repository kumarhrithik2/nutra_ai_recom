"""Evidence cards: what the research guides say about each nutrient, in a form that CODE can check.

A card (data/evidence_cards.json, drafted from the PDFs by build_cards.py, approved by your pharmacist) holds, per nutrient:
  kind                      "essential" (has a deficiency state / reference intake) or "nutraceutical" (no deficiency state)
  approved                  true once a pharmacist has reviewed the card
  risk_factors              [{text, ref, match}]  match = list of conditions on the customer's answers; ANY one true = the risk factor applies
  supplement_without_lab    "supported" | "not_supported" | "unknown"  (from the guide's evidence section)
  upper_limit               {amount, unit, confirmed}  supplemental upper intake from the guide (only used when confirmed)
The AI proposes; this module decides whether a product may be shown. Anything unclear fails closed: no product, food advice and
"see a doctor" instead.

A condition looks like {"field": "diet", "in": ["vegan"]}  or  {"field": "age", "gte": 60}  or  {"field": "bmi", "gte": 30}.
List answers (health history, medicines, digestive issues ...) match when ANY of their values is in "in".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MASS = {"mg": 1.0, "mcg": 0.001, "µg": 0.001, "ug": 0.001, "g": 1000.0}     # to milligrams
AMOUNT = re.compile(r"(\d[\d,]*\.?\d*)\s*(mg|mcg|µg|ug|g)\b", re.I)


def load_cards(path: Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("cards", {})


def _value(a: dict, field: str):
    if field == "bmi":
        h, w = a.get("height_cm"), a.get("weight_kg")
        return round(w / ((h / 100) ** 2), 1) if h and w else None
    return a.get(field)


def condition_true(cond: dict, a: dict) -> bool:
    v = _value(a, cond.get("field", ""))
    if v in (None, "", []):
        return False
    if "in" in cond:
        vals = set(v) if isinstance(v, (list, tuple, set)) else {v}
        return bool(vals & set(cond["in"]))
    if isinstance(v, (int, float)):
        return ("gte" not in cond or v >= cond["gte"]) and ("lte" not in cond or v <= cond["lte"])
    return False


def matched_risk_factors(card: dict, a: dict) -> list[dict]:
    return [rf for rf in card.get("risk_factors", [])
            if rf.get("match") and any(condition_true(c, a) for c in rf["match"])]


def has_matchers(card: dict) -> bool:
    return any(rf.get("match") for rf in card.get("risk_factors", []))


def gate(key: str, a: dict, cards: dict, policy: dict, *, lab: bool = False) -> dict:
    """May a PRODUCT be shown for this nutrient? -> {allowed, reason, matched (risk factor texts), card (bool)}."""
    card = cards.get(key)
    out = {"allowed": False, "reason": "", "matched": [], "card": bool(card)}
    if not card:
        out["reason"] = "we have no reviewed research summary for this nutrient"
        return out
    if policy.get("evidence_cards_require_approval", True) and not card.get("approved"):
        out["reason"] = "the research summary for this nutrient has not been approved yet"
        return out
    if lab:
        out.update(allowed=True)
        return out
    if card.get("kind") != "essential":
        out["reason"] = "our research says this is not something to supplement based on a questionnaire alone; ask a doctor about testing"
        return out
    if card.get("supplement_without_lab") == "not_supported":
        out["reason"] = "our research does not support supplementing this without a test showing a need"
        return out
    out["matched"] = [rf["text"] for rf in matched_risk_factors(card, a)]
    if not out["matched"]:
        out["reason"] = "none of your answers matches a risk factor documented in our research for this nutrient"
        return out
    out["allowed"] = True
    return out


def _names(key: str, vocab: dict) -> list[str]:
    names = [key.replace("_", " "), vocab["addresses"].get(key, "").lower()] + list(vocab.get("nutrient_aliases", {}).get(key, []))
    return [n for n in dict.fromkeys(names) if n and len(n) > 2]


def dose_over_limit(product: dict, key: str, card: dict | None, vocab: dict) -> str:
    """Compare the amount listed for this nutrient in the product with the guide's supplemental upper intake.
    Only runs when the pharmacist has confirmed the limit. Returns a sentence, or '' when fine / not comparable.
    The table does not say per serving or per pack, so a hit is a flag for the pharmacist, not a verdict."""
    ul = (card or {}).get("upper_limit") or {}
    if not ul.get("confirmed") or not ul.get("amount") or ul.get("unit", "").lower() not in MASS:
        return ""
    limit_mg = ul["amount"] * MASS[ul["unit"].lower()]
    pats = [re.compile(rf"\b{re.escape(n)}\b", re.I) for n in _names(key, vocab)]
    lines = [l for l in product.get("ingredients", []) if any(p.search(l) for p in pats)]
    elemental = [l for l in lines if "elemental" in l.lower() or re.search(r"\beq(uivalent|\.)", l, re.I)]
    for line in elemental or lines:
        for num, unit in AMOUNT.findall(line):
            amount = float(num.replace(",", ""))
            if amount * MASS[unit.lower()] > limit_mg:
                return (f"the listed amount ({amount:g} {unit.lower()} of {vocab['addresses'].get(key, key).lower()}) is above the "
                        f"upper intake of {ul['amount']:g} {ul['unit']} for supplements given in our research guide")
    return ""
