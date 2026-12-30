"""Diet classification, fewest-products bundling, and the is_answered regression."""
import bundle
import product_table as PT
from assessment import is_answered, parse_assessment
from conftest import SETTINGS, VOCAB, sample
from safety import evaluate, load_policy


def test_parse_diet_reads_the_companys_classification_column():
    assert PT.parse_diet("Veg / Vegan") == (["vegan"], False, True)
    assert PT.parse_diet("Likely Non-Veg (Conditional)") == (["non_vegetarian"], False, True)
    assert PT.parse_diet("Likely Non-Veg / Veg (Conditional)") == (["non_vegetarian"], True, True)
    assert PT.parse_diet("") == ([], False, False)


def _product(**kw):
    return {"id": "p", "name": "P", "diet_suitable": ["non_vegetarian"], "diet_conditional": False, "ingredients": [],
            "addresses": [], "allergens": [], "min_age": 0, "avoid_conditions": [], "interactions": [], **kw}


def _eval(product, diet, policy_change=None):
    a = parse_assessment({**sample("vegan_desk"), "diet": diet})
    policy = {**load_policy(SETTINGS.safety_policy_path), **(policy_change or {})}
    return evaluate(product, a, policy, VOCAB, None)


def test_non_veg_product_is_never_offered_to_a_vegan_or_vegetarian():
    d = _eval(_product(), "vegan")
    assert not d.allowed and any("not suitable" in r for r in d.reasons)
    assert _eval(_product(), "non_vegetarian").allowed


def test_conditional_product_gets_a_caution_for_vegetarians_and_is_excluded_for_vegans():
    p = _product(diet_conditional=True)
    assert not _eval(p, "vegan").allowed
    d = _eval(p, "vegetarian")
    assert d.allowed and any("label" in c for c in d.cautions)
    assert not _eval(p, "vegetarian", {"product_diet_conditional": "exclude"}).allowed


def test_is_answered_handles_a_list_of_dicts():
    a = parse_assessment(sample("vegan_desk"))
    a["extra_answers"] = [{"question": "sleep?", "answer": "6 hours"}]
    assert is_answered(a, "extra_answers") in (True, False)        # must not raise


def _table():
    return bundle.alias_table(VOCAB)


def test_contained_and_covers_read_ingredient_lines():
    p = _product(ingredients=["Vitamin D3 - 1000 IU", "Zinc - 10 mg", "Folate - 0.4 mg"], addresses=["calcium"])
    got = bundle.contained(p, _table())
    assert {"vitamin_d", "zinc"} <= set(got) and got["zinc"] == 10 * 1.0
    cov = bundle.covers(p, _table(), {"zinc": 5.0, "folate": 5.0})
    assert cov["calcium"] == "listed" and cov["zinc"] == "contains" and "folate" not in cov     # 0.4 mg < reference


def _item(uid, products):
    return {"uid": uid, "label": uid.title(), "case": "product_option",
            "products": [{"product": p, "kind": "listed", "cautions": []} for p in products]}


def test_select_prefers_one_product_that_covers_several_needs():
    multi = _product(id="multi", ingredients=["a", "b", "c"])
    only_a, only_b = _product(id="a1", ingredients=["a"]), _product(id="b1", ingredients=["b"])
    items = [_item("iron", [only_a, multi]), _item("zinc", [only_b, multi]), _item("folate", [multi])]
    chosen = bundle.select(items, 3)
    assert [c["product"]["id"] for c in chosen] == ["multi"] and len(chosen[0]["covers"]) == 3
    assert all([x["product"]["id"] for x in it["products"]] == ["multi"] for it in items)


def test_select_caps_the_list_and_keeps_food_advice_for_the_rest():
    items = [_item(f"n{i}", [_product(id=f"p{i}")]) for i in range(4)]
    chosen = bundle.select(items, 2)
    assert len(chosen) == 2
    assert [it["case"] for it in items].count("no_product") == 2
    assert bundle.select([_item("x", [_product(id="q")])], 0) == []


def test_prepare_merges_repeated_ids_and_takes_the_most_restrictive_diet():
    rows = [{"Standardized_Product_ID": "X-1", "Disease": "A", "Nutrient": "Zinc", "Ingredient": "Zinc - 10 mg",
             "Dietry Classification": "Veg / Vegan", "Product Brand Name": "Z"},
            {"Standardized_Product_ID": "X-1", "Disease": "B", "Nutrient": "Zinc", "Ingredient": "Zinc - 10 mg; Vitamin C - 40 mg",
             "Dietry Classification": "Likely Non-Veg (Conditional)", "Product Brand Name": "Z"}]
    prepared, report = PT.prepare(rows)
    assert len(prepared) == 1 and "differs" in report["x-1"]
    assert prepared[0]["Dietry Classification"] == "Likely Non-Veg (Conditional)"      # the least-suitable value wins (safe side)
