"""Evidence cards: the AI proposes, the cards decide whether a product may be shown."""
import json

import evidence
from assessment import parse_assessment
from conftest import SETTINGS, VOCAB, make_bot, sample

CARDS = evidence.load_cards(SETTINGS.evidence_path)
POLICY = json.loads(SETTINGS.safety_policy_path.read_text())


def A(**c):
    return parse_assessment(sample("vegan_desk", **c))


def test_product_needs_an_approved_card_a_matching_risk_factor_and_a_supplementable_nutrient():
    g = lambda key, a=None, **kw: evidence.gate(key, a or A(), CARDS, POLICY, **kw)
    ok = g("vitamin_b12")                                            # vegan diet matches a documented risk factor
    assert ok["allowed"] and ok["matched"] == ["Vegan or vegetarian diet without fortified foods"]
    assert not g("vitamin_d")["allowed"] and "risk factor" in g("vitamin_d")["reason"]
    assert g("vitamin_d", A(sun_exposure="Low"))["allowed"]
    assert "not been approved" in g("zinc")["reason"]                                          # card exists but unreviewed
    assert "no reviewed research" in g("calcium")["reason"]                                    # no card at all
    assert "questionnaire alone" in g("coq10")["reason"]                                       # nutraceutical: no deficiency state
    assert "without a test" in g("magnesium", A(alcohol="Regular"))["reason"]                  # guide: not without a lab test
    assert g("magnesium", lab=True)["allowed"]                                                 # a low lab value can open it
    assert evidence.gate("zinc", A(), CARDS, {**POLICY, "evidence_cards_require_approval": False})["allowed"]


def test_conditions_cover_lists_numbers_and_bmi():
    a = A(height_cm=160, weight_kg=90, medicine_types=["Metformin"], age=64)
    assert evidence.condition_true({"field": "medicine_types", "in": ["metformin"]}, a)
    assert evidence.condition_true({"field": "age", "gte": 60}, a)
    assert evidence.condition_true({"field": "bmi", "gte": 30}, a)
    assert not evidence.condition_true({"field": "bmi", "gte": 30}, A())          # height / weight not given


def test_dose_check_uses_the_confirmed_limit_and_prefers_the_elemental_line():
    card = CARDS["magnesium"]
    product = {"ingredients": ["Magnesium Glycinate - 2000 mg", "Equivalent to Elemental Magnesium - 440 mg"]}
    assert "440 mg" in evidence.dose_over_limit(product, "magnesium", card, VOCAB)
    assert not evidence.dose_over_limit({"ingredients": ["Elemental Magnesium - 200 mg"]}, "magnesium", card, VOCAB)
    assert not evidence.dose_over_limit(product, "magnesium", {**card, "upper_limit": {**card["upper_limit"], "confirmed": False}}, VOCAB)
    assert not evidence.dose_over_limit(product, "zinc", CARDS["zinc"], VOCAB)       # no limit on that card


def test_nutrient_without_matching_risk_factor_is_dropped_and_no_card_means_no_product():
    bot, _ = make_bot()
    r = bot.assess(sample("vegan_desk", diet="Eggetarian"))          # AI proposes iron; card lists vegan / vegetarian / heavy periods
    assert "iron" not in {f["nutrient"] for f in r["general"]} and "iron" in r["meta"]["dropped_no_risk_factor"]
    r = bot.assess(sample("vegan_desk", health_goal="x [[other]]"))   # vitamin A has no card: food advice only
    a = next(f for f in r["general"] if f["nutrient"] == "vitamin_a")
    assert a["products"] == [] and a["knowledge_basis"] == "general_knowledge"


def test_unapproved_cards_block_products_in_the_full_flow(tmp_path):
    import dataclasses
    doc = json.loads(SETTINGS.evidence_path.read_text())
    doc["cards"]["vitamin_b12"]["approved"] = False
    path = tmp_path / "cards.json"
    path.write_text(json.dumps(doc))
    bot, _ = make_bot(SETTINGS.model_copy(update=dict(evidence_path=path)))
    b12 = next(f for f in bot.assess(sample("vegan_desk"))["general"] if f["nutrient"] == "vitamin_b12")
    assert b12["case"] == "no_product" and "not been approved" in b12["no_product_reason"] and b12["products"] == []


def test_matched_risk_factor_is_shown_and_sent_to_the_writer():
    bot, spy = make_bot()
    r = bot.assess(sample("vegan_desk"))
    b12 = next(f for f in r["general"] if f["nutrient"] == "vitamin_b12")
    assert b12["matched_risk_factors"] and b12["matched_risk_factors"][0] in next(m for m in spy.sent if "<nutrients>" in m)
