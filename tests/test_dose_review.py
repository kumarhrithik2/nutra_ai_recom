"""Amount check (dose_review.py) and the raw product table import (product_table.prepare)."""
import dataclasses
import json
import shutil

import dose_review
import product_table
from conftest import CFG, SETTINGS, SpyProvider, VOCAB, sample
from embeddings import HashEmbedder
from recommender import Recommender
from store import CatalogStore

RESEARCH = """---
title: Vitamin B12 intake
nutrients: [vitamin_b12]
products: [b12-500]
evidence: company summary (sample)
---
## Intake
Healthy adults, including pregnant women, have no known harm from vitamin B12 supplements of up to 1000 mcg per day. Vitamin B12 is found mainly in animal foods.
"""


def bot_with(tmp_path, policy_extra=None, research=True, provider=None):
    cat = tmp_path / "catalog"
    shutil.copytree(SETTINGS.catalog_dir, cat)
    if research:
        (cat / "research" / "b12_intake.md").write_text(RESEARCH, encoding="utf-8")
    pol = json.loads((CFG / "safety_policy.json").read_text(encoding="utf-8"))
    pol.update({"dose_review": "ai", **(policy_extra or {})})
    (tmp_path / "policy.json").write_text(json.dumps(pol), encoding="utf-8")
    s = SETTINGS.model_copy(update=dict(safety_policy_path=tmp_path / "policy.json", catalog_dir=cat))
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(cat)
    provider = provider or SpyProvider()
    return Recommender(s, provider, store), provider


def b12(r):
    return next(x for x in r["general"] if x["nutrient"] == "vitamin_b12")


def test_product_kept_only_when_a_real_passage_shows_the_amount_is_within_range(tmp_path):
    bot, spy = bot_with(tmp_path)
    r = bot.assess(sample("vegan_desk"))
    f = b12(r)
    assert r["meta"]["llm_calls"] == 3 and r["meta"]["dose_review"] == "ok"
    assert f["case"] == "product_option" and f["products"][0]["amount_check"].startswith("listed amounts checked")
    dose = next(m for m in spy.sent if "<excerpts>" in m)
    assert "1000 mcg per day" in dose and "Vitamin B12 (methylcobalamin) 500 mcg" in dose
    assert "<excerpts>" not in next(m for m in spy.sent if "<nutrients>" in m)


def test_above_range_removes_the_product(tmp_path):
    bot, _ = bot_with(tmp_path)
    f = b12(bot.assess(sample("vegan_desk", health_goal="energy [[dosehigh]]")))
    assert f["case"] == "safety_concern" and f["products"] == []
    assert "above the intake range" in f["not_suggested"][-1]["reasons"][0]


def test_cannot_judge_and_invented_quotes_remove_the_product(tmp_path):
    bot, _ = bot_with(tmp_path)
    for marker in ("[[dosenone]]", "[[dosefake]]"):
        f = b12(bot.assess(sample("vegan_desk", health_goal=f"energy {marker}")))
        assert f["case"] == "no_product" and f["products"] == [], marker
        assert "could not confirm" in f["no_product_reason"]


def test_no_research_passage_means_no_product(tmp_path):
    bot, _ = bot_with(tmp_path, research=False)      # the fixture notes contain no amounts: the AI cannot judge
    f = b12(bot.assess(sample("vegan_desk")))
    assert f["case"] == "no_product" and f["products"] == []


def test_broken_reply_or_ai_failure_fails_closed(tmp_path):
    class Broken(SpyProvider):
        def respond(self, user, schema):
            if schema.__name__ == "DoseReply":
                return None
            return super().respond(user, schema)

    class Down(SpyProvider):
        def respond(self, user, schema):
            if schema.__name__ == "DoseReply":
                raise RuntimeError("network down")
            return super().respond(user, schema)

    for prov in (Broken(), Down()):
        bot, _ = bot_with(tmp_path / type(prov).__name__, provider=prov)
        r = bot.assess(sample("vegan_desk"))
        assert r["status"] == "ok" and b12(r)["products"] == [] and b12(r)["case"] == "no_product"


def test_policy_off_skips_the_check(tmp_path):
    bot, _ = bot_with(tmp_path, {"dose_review": "off"})
    r = bot.assess(sample("vegan_desk"))
    assert r["meta"]["llm_calls"] == 2 and r["meta"]["dose_review"] == "off" and b12(r)["case"] == "product_option"


def test_check_reply_rules():
    ex = {"D1": {"text": "Adults can take up to 400 mg of magnesium from supplements per day."}}
    good = {"id": "p", "verdict": "within_documented_range", "source": "D1", "quote": "up to 400 mg of magnesium from supplements"}
    R = lambda *rows: dose_review.DoseReply(reviews=list(rows))
    ok, _ = dose_review.check_reply(R(good), {"p"}, ex)
    assert ok["p"]["verdict"] == "within_documented_range"
    for bad in ({**good, "quote": "up to 900 mg of magnesium from supplements"}, {**good, "source": "D9"}, {**good, "quote": "up to 400 mg"},
                {**good, "quote": "Adults can take up to"}):
        res, _ = dose_review.check_reply(R(bad), {"p"}, ex)
        assert res["p"]["verdict"] == "cannot_judge" and not res["p"]["quote"]
    assert dose_review.check_reply(R(), {"p"}, ex)[0] is None          # a product with no verdict -> ask again


ROWS = [
    {"Standardized_Product_ID": "AB-1", "Disease": "Immunity", "Nutrient": "Zinc", "Ingredient": "Zinc - 10 mg; Vitamin C - 40 mg",
     "Product Brand Name": "Zinc C"},
    {"Standardized_Product_ID": "AB-1", "Disease": "Thyroid Wellness", "Nutrient": "Selenium", "Ingredient": "Zinc - 10 mg",
     "Product Brand Name": "Zinc C"},
    {"Standardized_Product_ID": "AB-2", "Disease": "Immunity", "Nutrient": "Vitamin D", "Ingredient": "Vitamin D3 - 600 IU",
     "Product Brand Name": "D3"},
    {"Standardized_Product_ID": "AB-2", "Disease": "Aging", "Nutrient": "Vitamin D3", "Ingredient": "Vitamin D3 - 400 IU",
     "Product Brand Name": "D3 tablets"},
]


def test_prepare_merges_repeated_ids_and_reports_conflicts():
    rows, warn = product_table.prepare(ROWS)
    assert len(rows) == 2
    m = {r["Standardized_Product_ID"]: product_table.row_to_meta(r, VOCAB) for r in rows}
    assert m["ab-1" if "ab-1" in m else "AB-1"]["addresses"] == ["zinc", "selenium"]
    z = m["AB-1"]
    assert z["ingredients"] == ["Zinc - 10 mg", "Vitamin C - 40 mg"] and "Immunity; Thyroid Wellness" in z["intended_use"]
    assert "differ" in warn["ab-2"] and "differ" in warn["ab-1"]      # rows that disagree are reported, never silently merged
    assert m["AB-2"]["addresses"] == ["vitamin_d"]


def test_safety_sidecar_fills_known_columns_and_blank_stays_unknown():
    safety = [{"product_id": "ab-1", "allergens": "none", "diet_suitable": "vegetarian", "interacts_with": "blood_thinners",
               "medicine_caution": "yes", "review_note": "x"}, {"product_id": "zz-9", "allergens": "soy"}]
    rows, warn = product_table.prepare(ROWS, safety)
    m = {r["Standardized_Product_ID"]: product_table.row_to_meta(r, VOCAB) for r in rows}
    z, d = m["AB-1"], m["AB-2"]
    assert z["allergens_unknown"] is False and z["diet_suitable"][0] == "vegetarian" and z["medicine_caution"] is True
    assert z["interacts_with"] == ["blood_thinners"]
    assert d["allergens_unknown"] is True and d["diet_unknown"] is True and d["medicine_caution"] is False   # not in sidecar: unknown
    assert "zz-9" in warn["(product_safety.csv)"]
