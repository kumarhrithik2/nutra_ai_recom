from assessment import parse_assessment
from conftest import SETTINGS, VOCAB, make_store, sample
import safety

POLICY = safety.load_policy(SETTINGS.safety_policy_path)
STORE = make_store()
PRODUCT = {p["id"]: p for p in STORE.all_active_products()}


def decide(pid, policy=POLICY, **changes):
    return safety.evaluate(PRODUCT[pid], parse_assessment(sample("vegan_desk", **changes)), policy, VOCAB)


def test_allergy_and_diet_exclusions():
    assert not decide("whey-24", allergies=["Dairy"]).allowed
    assert not decide("vitd3-1000").allowed                      # vegan customer, non-vegan product
    assert decide("vitd3-1000", diet="Eggetarian").allowed         # vegetarian product suits eggetarian
    assert decide("b12-500").allowed                               # vegan product suits everyone


def test_blood_thinner_policy():
    base = dict(diet="Non-Vegetarian", regular_medicines="Yes")
    assert not decide("omega3-1000", blood_thinners="Yes", **base).allowed
    assert not decide("omega3-1000", blood_thinners="I don't know", **base).allowed
    soft = {**POLICY, "blood_thinners_unknown": "caution"}
    d = decide("omega3-1000", soft, blood_thinners="I don't know", **base)
    assert d.allowed and d.cautions
    assert decide("omega3-1000", blood_thinners="No", **base).allowed is True


def test_conditions_pregnancy_and_medicines():
    assert decide("ashwa-600", health_history=["Thyroid"]).cautions                  # caution, still allowed
    assert not decide("ashwa-600", pregnant_or_breastfeeding="Yes").allowed         # contraindicated
    d = decide("ashwa-600")                                                          # female, pregnancy not answered
    assert d.allowed and any("pregnancy" in c for c in d.cautions)
    assert decide("ashwa-600", regular_medicines="Yes", blood_thinners="No").cautions
    assert any("incomplete" in c for c in decide("zinc-15", health_history=["I don't know"]).cautions) is False  # zinc has no flags


def test_minors_and_unknown_allergy():
    assert not decide("b12-500", age=15).allowed
    assert decide("b12-500", allergies=["I don't know"]).cautions


def test_nutrient_hold_and_food_filters():
    import foods
    rules = safety.load_nutrient_rules(SETTINGS.nutrient_safety_path)
    a = parse_assessment(sample("vegan_desk", health_history=["Kidney"]))
    assert safety.nutrient_hold("vitamin_d", a, rules, VOCAB)
    assert not safety.nutrient_hold("vitamin_b12", a, rules, VOCAB)
    fl = foods.load_foods(SETTINGS.foods_path)
    vegan = parse_assessment(sample("vegan_desk"))
    got = foods.candidates("vitamin_b12", vegan, fl, 10)
    assert got and all(f["diet"] == "vegan" for f in got)
    dairy = parse_assessment(sample("vegan_desk", diet="Vegetarian", allergies=["Dairy"]))
    assert not any("dairy" in f["allergens"] for f in foods.candidates("calcium", dairy, fl, 20))
    unsure = parse_assessment(sample("vegan_desk", diet="Vegetarian", allergies=["I don't know"]))
    assert not any(f["allergens"] for f in foods.candidates("calcium", unsure, fl, 20))


def test_products_with_unknown_diet_or_allergens_are_handled_conservatively():
    unknown = {**PRODUCT["b12-500"], "diet_unknown": True, "diet_suitable": [], "allergens_unknown": True, "allergens": []}
    ev = lambda **c: safety.evaluate(unknown, parse_assessment(sample("vegan_desk", **c)), POLICY, VOCAB)
    assert not ev().allowed                                                    # vegan customer, diet not in the table
    nv = ev(diet="Non-Vegetarian", allergies=["None"])
    assert nv.allowed and any("allergens" in c for c in nv.cautions)           # allowed, but check the label
    assert not ev(diet="Non-Vegetarian", allergies=["Nuts"]).allowed           # listed an allergy, product has no allergen data
    soft = {**POLICY, "product_diet_unknown": "caution", "product_allergens_unknown": "caution"}
    d = safety.evaluate(unknown, parse_assessment(sample("vegan_desk", allergies=["Nuts"])), soft, VOCAB)
    assert d.allowed and len(d.cautions) >= 2
