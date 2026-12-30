"""Food suggestions: Python picks the SAFE candidate foods, the AI only chooses among them and writes a short tip."""
from __future__ import annotations

import json
from pathlib import Path

from safety import DIET_ACCEPTS


def load_foods(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["foods"]


def candidates(nutrient: str, a: dict, foods: list[dict], limit: int) -> list[dict]:
    """Foods that are a source of `nutrient` AND fit the customer's diet, allergies and health history."""
    return _fitting(a, foods, nutrient)[:limit]


def general(a: dict, foods: list[dict], limit: int = 8) -> list[dict]:
    """A varied set of everyday foods that fit the customer's diet, allergies and health history (no nutrient claim).
    Greedy: each pick adds the most nutrients not yet covered, so fruits, vegetables, pulses, grains and so on all appear."""
    pool, covered, out = _fitting(a, foods, None), set(), []
    while pool and len(out) < limit:
        best = max(pool, key=lambda f: len(set(f["nutrients"]) - covered))
        if not set(best["nutrients"]) - covered and out:
            break
        out.append(best)
        covered |= set(best["nutrients"])
        pool.remove(best)
    return out


def _fitting(a: dict, foods: list[dict], nutrient: str | None) -> list[dict]:
    accepted = DIET_ACCEPTS[a["diet"]]
    allergies = set(a["allergies"]) - {"none"}
    unsure_allergy = bool({"unknown", "other"} & allergies)
    history = set(a["health_history"]) - {"none"}
    unsure_history = bool({"unknown", "other"} & history)
    digestive = set(a.get("digestive_issues") or [])
    out = []
    for f in foods:
        if (nutrient and nutrient not in f["nutrients"]) or f["diet"] not in accepted:
            continue
        if set(f["allergens"]) & allergies or (unsure_allergy and f["allergens"]):
            continue
        if set(f["avoid_conditions"]) & history or (unsure_history and f["avoid_conditions"]):
            continue
        if "lactose_intolerance" in digestive and "dairy" in f["allergens"]:
            continue
        if "coeliac" in digestive and "gluten" in f["allergens"]:
            continue
        out.append(f)
    return out
