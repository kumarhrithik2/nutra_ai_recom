"""Step 3 of the pipeline: hard safety screening in plain Python. The AI never decides these.

For every candidate product we apply, in order: age, allergies, diet, blood thinners, health conditions,
pregnancy/breastfeeding, regular medicines. Result per product: allowed (with optional cautions) or excluded
(with human-readable reasons). Product facts such as allergens or interactions come from the company's
product files, written/approved by your pharmacist; the policy for unknown answers is data/safety_policy.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DIET_ACCEPTS = {  # a product listed for X is also fine for every less strict diet
    "vegan": {"vegan"},
    "vegetarian": {"vegetarian", "vegan"},
    "eggetarian": {"eggetarian", "vegetarian", "vegan"},
    "non_vegetarian": {"non_vegetarian", "eggetarian", "vegetarian", "vegan"},
}


@dataclass
class Decision:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)    # why it was excluded
    cautions: list[str] = field(default_factory=list)   # allowed, but with a warning
    safety_flag: bool = False                           # excluded for a SAFETY reason (not just diet fit)


def load_policy(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_nutrient_rules(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["nutrients"]


def evaluate(product: dict, a: dict, policy: dict, vocab: dict, nutrient_rules: dict | None = None) -> Decision:
    d = Decision()
    cond_labels = vocab["conditions"]
    min_age = product.get("min_age", policy.get("default_min_age", 18))
    if a["age"] < min_age:
        d.reasons.append(f"not recommended under age {min_age}")
        d.safety_flag = True

    allergies = set(a["allergies"])
    for allergen in product.get("allergens", []):
        if allergen in allergies:
            d.reasons.append(f"contains {allergen}, which you listed as an allergy")
            d.safety_flag = True
    if "other" in allergies:
        d.cautions.append("You listed another allergy: please check the full ingredient list first.")
    if "unknown" in allergies:
        d.cautions.append("You are not sure about your allergies: please check the ingredient list first.")

    if product.get("allergens_unknown"):
        if allergies - {"none"} and policy.get("product_allergens_unknown", "exclude_if_allergy") == "exclude_if_allergy":
            d.reasons.append("we do not have allergen information for this product and you listed an allergy")
            d.safety_flag = True
        else:
            d.cautions.append("Please check the product's ingredient list for allergens before buying.")
    suited = product.get("diet_suitable", [])
    if product.get("diet_conditional") and a["diet"] != "non_vegetarian":
        # classified "Non-Veg / Veg (Conditional)": suitable for vegetarians only if its source is confirmed vegetarian
        if a["diet"] == "vegan" or policy.get("product_diet_conditional", "caution") == "exclude":
            d.reasons.append(f"its source is only conditionally suitable, so we cannot confirm it for a {a['diet'].replace('_', '-')} diet")
        else:
            d.cautions.append("Our product list marks this one as 'conditional' for vegetarians: please check the label for a "
                              "vegetarian mark before buying.")
    elif product.get("diet_unknown") and a["diet"] != "non_vegetarian":
        if policy.get("product_diet_unknown", "exclude") == "exclude":
            d.reasons.append(f"we do not yet have diet-suitability information for this product ({a['diet'].replace('_', '-')} diet)")
        else:
            d.cautions.append("Please check the label to confirm this suits your diet.")
    elif suited and not (DIET_ACCEPTS[a["diet"]] & set(suited)):
        d.reasons.append(f"not suitable for a {a['diet'].replace('_', '-')} diet")

    rules = [(nutrient_rules or {}).get(n, {}) for n in product.get("addresses", [])]
    interacts = set(product.get("interacts_with", []))
    if any(r.get("blood_thinners") for r in rules):  # documented in the research guides for this nutrient
        interacts.add("blood_thinners")
    if "blood_thinners" in interacts:
        if a["blood_thinners"] == "yes":
            d.reasons.append("may interact with blood thinners, which you take")
            d.safety_flag = True
        elif a["blood_thinners"] == "unknown":
            if policy.get("blood_thinners_unknown") == "exclude":
                d.reasons.append("may interact with blood thinners and you are not sure whether you take them")
                d.safety_flag = True
            else:
                d.cautions.append("This product may interact with blood thinners: check with your doctor first.")

    history = set(a["health_history"]) - {"none", "unknown", "other"}
    pregnancy = a.get("pregnant_or_breastfeeding")
    if pregnancy == "yes":
        history.add("pregnancy_breastfeeding")
    flagged = set(product.get("contraindicated_with", [])) | set(product.get("caution_conditions", []))
    for cond in sorted(history & set(product.get("contraindicated_with", []))):
        d.reasons.append(f"not suitable with {cond_labels.get(cond, cond)}")
        d.safety_flag = True
    rule_exclude = {c for r in rules for c in r.get("exclude_conditions", [])}
    for cond in sorted(history & rule_exclude - set(product.get("contraindicated_with", []))):
        d.reasons.append(f"our research guides advise caution with {cond_labels.get(cond, cond)} for this nutrient")
        d.safety_flag = True
    for cond in sorted(history & {c for r in rules for c in r.get("caution_conditions", [])}):
        d.cautions.append(f"Because of your {cond_labels.get(cond, cond)}, check with your doctor before using this.")
    flagged_rules = rule_exclude | {c for r in rules for c in r.get("caution_conditions", [])}
    if flagged_rules and {"unknown", "other"} & set(a["health_history"]):
        d.cautions.append("Your health history is incomplete: check with your doctor or pharmacist before using this.")
    for cond in sorted(history & set(product.get("caution_conditions", [])) - set(product.get("contraindicated_with", []))):
        d.cautions.append(f"Because of your {cond_labels.get(cond, cond)}, check with your doctor before using this.")
    if flagged and {"unknown", "other"} & set(a["health_history"]):
        d.cautions.append("Your health history is incomplete: check with your doctor or pharmacist before using this.")
    if "pregnancy_breastfeeding" in flagged and pregnancy != "yes" and pregnancy != "no":
        if a["gender"] in ("female", "other", "prefer_not_to_say") and 12 <= a["age"] <= 55:
            if policy.get("pregnancy_unknown") == "exclude":
                d.reasons.append("not suitable in pregnancy or breastfeeding and your status is unknown")
            else:
                d.cautions.append("Not suitable in pregnancy or breastfeeding: please check if this applies to you.")

    meds = sorted({m.strip() for r in rules for m in r.get("interacting_medicines", "").split(",") if m.strip()})
    if a["regular_medicines"] in ("yes", "unknown") and (meds or product.get("medicine_caution")):
        if meds and policy.get("medicines_interaction", "exclude") == "exclude":
            d.reasons.append("our research guides list possible interactions with some regular medicines "
                             f"(for example {', '.join(meds[:3])}) and we cannot tell which medicines you take")
            d.safety_flag = True
        else:
            d.cautions.append("You take (or may take) regular medicines: check with your doctor or pharmacist first.")
    d.allowed = not d.reasons
    d.cautions = list(dict.fromkeys(d.cautions))
    return d


def screen(products: list[dict], a: dict, policy: dict, vocab: dict, nutrient_rules: dict | None = None):
    allowed, excluded = [], []
    for p in products:
        decision = evaluate(p, a, policy, vocab, nutrient_rules)
        (allowed if decision.allowed else excluded).append((p, decision))
    return allowed, excluded


def nutrient_hold(nutrient: str, a: dict, nutrient_rules: dict, vocab: dict) -> list[str]:
    """Conditions in the customer's history for which our research guides advise caution with this nutrient
    (kidney disease and potassium, thyroid disease and iodine, ...). Non-empty -> no product AND no food advice for
    it: the customer is told to talk to a doctor instead."""
    rule = nutrient_rules.get(nutrient, {})
    history = set(a["health_history"]) - {"none", "unknown", "other"}
    if a.get("pregnant_or_breastfeeding") == "yes":
        history.add("pregnancy_breastfeeding")
    return [f"{vocab['conditions'].get(c, c)}" for c in sorted(history & set(rule.get("exclude_conditions", [])))]
