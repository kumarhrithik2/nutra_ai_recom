"""PDF ingestion (3 real layouts), idempotency, nutrient safety rules, lab evidence."""
import dataclasses
import json
import shutil

import pytest

from conftest import SETTINGS, SpyProvider, VOCAB, make_bot, make_store, sample
from embeddings import HashEmbedder
from store import CatalogStore

canvas = pytest.importorskip("reportlab.pdfgen.canvas")

# Text copied from the real guides, in the three layouts found.
LAYOUT_A = [  # one chapter per nutrient
    "Trace Minerals & Vitamin D – Nutritional and Scientific Research Guide Page 1",
    "IODINE", "Nutritional, Clinical and Nutraceutical Research Guide", "Introduction",
    "Iodine is an essential trace element and a component of thyroid hormones thyroxine (T4) and triiodothyronine (T3).",
    "3. Risk Factors for Inadequate Intake",
    "Low use of iodized salt; diets with little seafood, dairy or eggs; pregnancy and lactation; restrictive diets.",
    "10. Safety: Contraindications and Drug Interactions",
    "Both deficiency and excess can disrupt thyroid function. High iodine with antithyroid medicines may alter control.",
    "NEWPAGE",
    "Trace Minerals & Vitamin D – Nutritional and Scientific Research Guide Page 2",
    "VITAMIN D", "Nutritional, Clinical and Nutraceutical Research Guide",
    "3. Risk Factors for Inadequate Intake",
    "Limited sun exposure; darker skin pigmentation; older age; covering clothing; obesity; chronic kidney or liver disease.",
    "10. Safety: Contraindications and Drug Interactions",
    "Excess supplemental vitamin D can cause hypercalcemia and kidney injury. Thiazide diuretics may raise the risk.",
]
LAYOUT_B = [  # table rows, nutrient named first
    "Vitamin B Complex – Nutritional and Scientific Research Guide Page 3",
    "3. Risk Factors for Inadequate Intake",
    "B6 Kidney disease, malabsorption and certain medicines.",
    "B12 Vegan diet without fortified sources, pernicious anaemia, older age, metformin or long-term acid-suppressing",
    "medicines.",
]
LAYOUT_C = [  # section-first, headed blocks
    "Anemia / Iron Deficiency – Nutritional and Scientific Research Guide Page 2",
    "3. IRON", "Risk factors for inadequate intake or iron deficiency",
    "Heavy menstrual bleeding, pregnancy, rapid growth, low-iron diets, frequent blood donation and malabsorption.",
    "Safety: contraindications and drug interactions",
    "Iron can interact with levothyroxine, levodopa, some antibiotics and calcium. Keep iron away from children.",
    "5. VITAMIN B12", "Risk factors for inadequate intake or absorption",
    "Vegan diet without fortified foods or supplements; pernicious anaemia; long-term metformin use.",
]


def make_pdf(path, lines):
    c = canvas.Canvas(str(path))
    y = 800
    for line in lines:
        if line == "NEWPAGE":
            c.showPage()
            y = 800
            continue
        c.setFont("Helvetica", 9)
        c.drawString(40, y, line.replace("–", "-"))
        y -= 14
    c.save()


@pytest.fixture
def pdf_catalog(tmp_path):
    root = tmp_path / "catalog"
    shutil.copytree(SETTINGS.catalog_dir, root)
    (root / "pdfs").mkdir()
    make_pdf(root / "pdfs" / "a.pdf", LAYOUT_A)
    make_pdf(root / "pdfs" / "b.pdf", LAYOUT_B)
    make_pdf(root / "pdfs" / "c.pdf", LAYOUT_C)
    return root


def chunks_of(store, source):
    return store.db.execute("SELECT heading, text, nutrients, ref FROM chunks WHERE source = ?", (source,)).fetchall()


def test_three_layouts_are_split_and_tagged_by_nutrient_and_section(pdf_catalog):
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    report = store.ingest_folder(pdf_catalog)
    assert not report["errors"], report["errors"]
    a = {(r["heading"], r["nutrients"]): r for r in chunks_of(store, "pdfs/a.pdf")}
    assert ("Iodine > Risk factors", ",iodine,") in a
    assert ("Vitamin D > Safety and interactions", ",vitamin_d,") in a
    assert "p.2" in a[("Vitamin D > Risk factors", ",vitamin_d,")]["ref"]          # page numbers survive
    assert not any("Page 1" in r["text"] for r in chunks_of(store, "pdfs/a.pdf"))    # page headers removed
    b = {r["nutrients"]: r["text"] for r in chunks_of(store, "pdfs/b.pdf")}          # table rows split by nutrient
    assert ",vitamin_b6," in b and ",vitamin_b12," in b and "metformin" in b[",vitamin_b12,"]
    assert "Kidney" not in b[",vitamin_b12,"]
    c = {(r["heading"]): r["text"] for r in chunks_of(store, "pdfs/c.pdf")}
    assert "levothyroxine" in c["Iron > Safety and interactions"]
    assert "metformin" in c["Vitamin B12 > Risk factors"]


def test_nutrient_filtered_search_returns_the_right_pdf_chunk(pdf_catalog):
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(pdf_catalog)
    hit = store.search_chunks("risk factors sun exposure", k=1, kinds=["research"], nutrients=["vitamin_d"])[0]
    assert hit["source"] == "pdfs/a.pdf" and "sun exposure" in hit["text"] and "a.pdf, p.2" in hit["ref"]


def test_pdfs_are_processed_once_changed_ones_again_bad_ones_reported(pdf_catalog):
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(pdf_catalog)
    again = store.ingest_folder(pdf_catalog)
    assert not again["added"] and {"pdfs/a.pdf", "pdfs/b.pdf", "pdfs/c.pdf"} <= set(again["unchanged"])
    assert again["embedded"] == 0                                                    # nothing re-embedded
    make_pdf(pdf_catalog / "pdfs" / "b.pdf", LAYOUT_B + ["B1 Poor dietary intake, alcohol dependence and bariatric surgery."])
    (pdf_catalog / "pdfs" / "broken.pdf").write_bytes(b"not a pdf")
    third = store.ingest_folder(pdf_catalog)
    assert list(third["added"]) == ["pdfs/b.pdf"] and "pdfs/broken.pdf" in third["errors"]
    (pdf_catalog / "pdfs" / "c.pdf").unlink()
    assert store.ingest_folder(pdf_catalog)["removed"] == ["pdfs/c.pdf"]
    assert not chunks_of(store, "pdfs/c.pdf")


def test_research_from_pdf_reaches_the_write_prompt_and_is_labelled(pdf_catalog):
    spy = SpyProvider()
    from recommender import Recommender
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(pdf_catalog)
    r = Recommender(SETTINGS, spy, store).assess(sample("prior_b12_vegetarian"))
    write = next(m for m in spy.sent if "<nutrients>" in m)
    assert r["status"] == "ok" and "metformin" in write and "[R" in write
    b12 = next(f for f in r["general"] if f["nutrient"] == "vitamin_b12")
    assert b12["knowledge_basis"] == "company_research" and any("c.pdf" in x for x in b12["research_refs"])


def test_nutrient_without_company_research_is_labelled_general_knowledge():
    bot, _ = make_bot()
    r = bot.assess(sample("vegan_desk", health_goal="energy [[other]]"))
    a = next(f for f in r["general"] if f["nutrient"] == "vitamin_a")     # 'other:Vitamin A' maps onto the menu key
    assert a["knowledge_basis"] == "general_knowledge" and a["research_refs"] == []


def test_nutrient_rules_from_the_guides_withhold_products_and_food_advice():
    bot, _ = make_bot()
    r = bot.assess(sample("vegan_desk", diet="Non-Vegetarian", health_history=["Kidney"], sun_exposure="Low"))
    d = next(x for x in r["general"] if x["nutrient"] == "vitamin_d")
    assert d["case"] == "condition_hold" and d["products"] == [] and d["foods"] == []
    assert "doctor" in d["doctor_advice"]
    r = bot.assess(sample("vegan_desk", diet="Non-Vegetarian", sun_exposure="Low"))
    d = next(x for x in r["general"] if x["nutrient"] == "vitamin_d")
    assert d["case"] == "product_option" and d["foods"]


def test_medicines_policy_can_be_relaxed_to_a_caution(tmp_path):
    form = sample("vegan_desk", diet="Non-Vegetarian", sun_exposure="Low", regular_medicines="Yes", blood_thinners="No")
    bot, _ = make_bot()
    d = next(x for x in bot.assess(form)["general"] if x["nutrient"] == "vitamin_d")
    assert d["case"] == "safety_concern"
    policy = json.loads(SETTINGS.safety_policy_path.read_text())
    policy["medicines_interaction"] = "caution"
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    bot, _ = make_bot(SETTINGS.model_copy(update=dict(safety_policy_path=path)))
    d = next(x for x in bot.assess(form)["general"] if x["nutrient"] == "vitamin_d")
    assert d["case"] == "product_option" and d["products"][0]["cautions"]


def test_low_lab_value_is_a_separate_section_and_never_confirmation():
    bot, _ = make_bot()
    lab = {"vitamin_d": {"value": 12, "unit": "ng/mL", "ref_low": 30, "ref_high": 100}}
    r = bot.assess(sample("vegan_desk", diet="Non-Vegetarian", health_history=["None"], regular_medicines="No",
                          blood_thinners="No", allergies=["None"], lab_results=lab))
    assert "vitamin_d" not in {f["nutrient"] for f in r["general"]}          # general part does not use labs
    f = r["lab_supported"][0]
    assert f["lab"]["status"] == "low" and "12" in f["lab"]["text"] and f["case"] == "product_option"
    assert "doctor" in f["doctor_advice"] and "confirmed" not in f["explanation"].lower()


def test_normal_lab_value_is_only_noted_and_a_range_is_required():
    bot, _ = make_bot()
    lab = {"vitamin_d": {"value": 45, "unit": "ng/mL", "ref_low": 30, "ref_high": 100}}
    r = bot.assess(sample("vegan_desk", lab_results=lab))
    f = r["lab_supported"][0]
    assert f["case"] == "lab_info" and f["products"] == [] and "not listed as a need" in f["explanation"]
    bad = bot.assess(sample("vegan_desk", lab_results={"vitamin_d": {"value": 12}, "zinc": 3}))
    assert bad["status"] == "invalid" and len(bad["errors"]) == 2


def test_the_prompt_never_contains_unrelated_pdf_text(pdf_catalog):
    spy = SpyProvider()
    from recommender import Recommender
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(pdf_catalog)
    Recommender(SETTINGS, spy, store).assess(sample("prior_b12_vegetarian"))
    assert "iodized salt" not in "".join(spy.sent) and "thyroid hormones" not in "".join(spy.sent)


def test_cards_are_drafted_from_the_pdf_text_for_a_pharmacist_to_review(pdf_catalog):
    import build_cards
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(pdf_catalog)
    d = build_cards.build_card(store, "vitamin_d", "Vitamin D")
    assert d["kind"] == "essential" and d["approved"] is False and d["chunks_found"]
    sun = next(rf for rf in d["risk_factors"] if "sun exposure" in rf["text"])
    assert {"field": "sun_exposure", "in": ["low"]} in sun["match"] and "a.pdf, p.2" in sun["ref"]
    assert any({"field": "age", "gte": 60} in (rf["match"] or []) for rf in d["risk_factors"])      # 'older age'
    b12 = build_cards.build_card(store, "vitamin_b12", "Vitamin B12")
    assert any({"field": "medicine_types", "in": ["metformin"]} in (rf["match"] or []) for rf in b12["risk_factors"])
    assert build_cards.sentence_limit("Adults: 350 mg/day UL from supplements and medications only.")["amount"] == 350
    assert build_cards.sentence_limit("Adults: 350 mg/day UL")["confirmed"] is False
    assert build_cards.build_card(store, "coq10", "Coenzyme Q10")["kind"] == "nutraceutical"
