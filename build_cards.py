"""Draft the evidence cards from the research PDFs you already loaded (python ingest.py), for a pharmacist to review.

    python build_cards.py                 write draft cards to data/evidence_cards.json (existing cards are never overwritten)
    python build_cards.py --force         rebuild every card that is not approved
    python build_cards.py --list          one line per card: kind, approved, risk factors, limit
    python build_cards.py --show iron     print one card
    python build_cards.py --approve iron,zinc --by "Dr Name"    mark cards as reviewed (after you have checked / edited them)

No AI is used. Text comes straight from the guides' "Risk factors", "Upper limit" and "Evidence" sections (with file and page).
The machine-readable part (which customer answers match a risk factor) is a keyword guess: CHECK every `match` and `kind`."""
from __future__ import annotations

import datetime
import json
import re
import sys

from config import get_settings
from evidence import AMOUNT, MASS
from embeddings import NullEmbedder
from store import CatalogStore

ESSENTIAL = {"vitamin_a", "vitamin_b1", "vitamin_b2", "vitamin_b3", "vitamin_b5", "vitamin_b6", "vitamin_b7", "vitamin_b12",
             "vitamin_b_complex", "vitamin_c", "vitamin_d", "vitamin_e", "vitamin_k", "folate", "choline", "calcium", "iron",
             "magnesium", "zinc", "iodine", "selenium", "potassium", "copper", "manganese", "protein", "omega_3"}

LOW = ["rarely", "never"]
# keyword in a risk-factor clause -> condition on the customer's answers (a clause may trigger several; ANY one applies)
KEYWORDS = [
    (r"\bvegan\b", {"field": "diet", "in": ["vegan"]}),
    (r"\bvegetarian\b|plant-based|strict vegetarian", {"field": "diet", "in": ["vegan", "vegetarian"]}),
    (r"limited sun|low sun|sun exposure|sunlight|indoor|covering clothing", {"field": "sun_exposure", "in": ["low"]}),
    (r"older age|ageing|aging|elderly|older adults", {"field": "age", "gte": 60}),
    (r"pregnan|lactation|breastfeeding", {"field": "pregnant_or_breastfeeding", "in": ["yes"]}),
    (r"menstrua|menorrh", {"field": "heavy_periods", "in": ["yes"]}),
    (r"alcohol", {"field": "alcohol", "in": ["regular"]}),
    (r"smok|tobacco", {"field": "tobacco", "in": ["yes"]}),
    (r"metformin", {"field": "medicine_types", "in": ["metformin"]}),
    (r"proton[- ]pump|acid[- ]suppress|antacid|acid reduc", {"field": "medicine_types", "in": ["acid_reducers"]}),
    (r"diuretic", {"field": "medicine_types", "in": ["diuretics"]}),
    (r"anticonvuls|antiepilep", {"field": "medicine_types", "in": ["anticonvulsants"]}),
    (r"malabsorption|coeliac|celiac|crohn|inflammatory bowel|chronic diarrh|bariatric|gastric surgery|gastrointestinal|gut disorder",
     {"field": "digestive_issues", "in": ["coeliac", "chronic_diarrhoea", "stomach_surgery"]}),
    (r"lactose", {"field": "digestive_issues", "in": ["lactose_intolerance"]}),
    (r"dairy|milk", {"field": "dairy_intake", "in": LOW}),
    (r"fruit|vegetable", {"field": "fruit_veg_intake", "in": LOW}),
    (r"whole grain|pulses|legumes|lentils|leafy|green", {"field": "greens_pulses_intake", "in": LOW}),
    (r"oily fish|seafood|\bfish\b|red meat|\bmeat\b|poultry", {"field": "fish_meat_intake", "in": LOW}),
    (r"\begg", {"field": "egg_intake", "in": LOW}),
    (r"\btea\b|coffee", {"field": "tea_coffee_with_meals", "in": ["yes"]}),
    (r"kidney", {"field": "health_history", "in": ["kidney"]}),
    (r"\bliver\b", {"field": "health_history", "in": ["liver"]}),
    (r"diabet", {"field": "health_history", "in": ["diabetes"]}),
    (r"thyroid", {"field": "health_history", "in": ["thyroid"]}),
    (r"\bpcos\b|polycystic", {"field": "health_history", "in": ["pcos"]}),
    (r"obes", {"field": "bmi", "gte": 30}),
]


def matchers_for(clause: str) -> list[dict] | None:
    found = [c for pat, c in KEYWORDS if re.search(pat, clause, re.I)]
    return found or None


def clauses(text: str) -> list[str]:
    parts = [p.strip(" .") for p in re.split(r";|\.\s", text) if len(p.strip()) > 8]
    return list(dict.fromkeys(parts))


def sentence_limit(text: str) -> dict | None:
    """First 'UL ... 350 mg' style statement in an upper-limit section; always needs the pharmacist's confirmation."""
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        if re.search(r"\bUL\b|upper (intake )?limit", sent, re.I):
            m = AMOUNT.search(sent)
            if m and m.group(2).lower() in MASS:
                return {"amount": float(m.group(1).replace(",", "")), "unit": m.group(2).lower(), "applies_to": "supplements",
                        "text": sent.strip()[:300], "confirmed": False}
    return None


def build_card(store: CatalogStore, key: str, label: str) -> dict:
    rows = store.db.execute("SELECT heading, text, ref FROM chunks WHERE kind = 'research' AND nutrients LIKE ? ORDER BY id",
                            (f"%,{key},%",)).fetchall()
    by = lambda sec: [r for r in rows if r["heading"].lower().endswith(sec)]
    risk, refs = [], set()
    for r in by("risk factors"):
        for c in clauses(r["text"]):
            risk.append({"text": c, "ref": r["ref"], "match": matchers_for(c)})
            refs.add(r["ref"])
    ul = None
    for r in by("upper limit"):
        ul = ul or sentence_limit(r["text"])
        refs.add(r["ref"])
    ev = " ".join(r["text"] for r in by("evidence"))[:600]
    kind = "essential" if key in ESSENTIAL else "nutraceutical"
    return {"label": label, "kind": kind, "approved": False,
            "supplement_without_lab": "not_supported" if kind == "nutraceutical" else "unknown",
            "evidence_grade": None, "evidence_text": ev, "risk_factors": risk, "upper_limit": ul,
            "sources": sorted(x for x in refs if x), "chunks_found": len(rows),
            "review_note": "DRAFT built from the PDFs by build_cards.py. Check kind, every risk factor's match, supplement_without_lab and upper_limit, then set approved to true."}


def main() -> int:
    s = get_settings()
    args = sys.argv[1:]
    vocab = json.loads(s.vocab_path.read_text(encoding="utf-8"))
    path = s.evidence_path
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cards": {}}
    cards = doc.setdefault("cards", {})
    if "--list" in args:
        for k, c in cards.items():
            n = len(c.get("risk_factors", []))
            m = sum(1 for r in c.get("risk_factors", []) if r.get("match"))
            ul = c.get("upper_limit") or {}
            print(f"{k:20} {c.get('kind'):13} approved={str(c.get('approved')):5} risk factors {m}/{n} with match  "
                  f"limit={ul.get('amount', '-')} {ul.get('unit', '')}{' (confirmed)' if ul.get('confirmed') else ''}")
        return 0
    if "--show" in args:
        print(json.dumps(cards.get(args[args.index("--show") + 1]), indent=2, ensure_ascii=False))
        return 0
    if "--approve" in args:
        who = args[args.index("--by") + 1] if "--by" in args else ""
        if not who:
            sys.exit('Add who reviewed them:  --by "Dr Name"')
        for k in args[args.index("--approve") + 1].split(","):
            if k not in cards:
                sys.exit(f"No card named {k}")
            cards[k].update(approved=True, approved_by=who, approved_on=datetime.date.today().isoformat())
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        print("Approved:", args[args.index("--approve") + 1])
        return 0
    store = CatalogStore(s.db_path, NullEmbedder(), vocab)
    if not store.db.execute("SELECT 1 FROM chunks WHERE kind = 'research' LIMIT 1").fetchone():
        sys.exit("No research chunks found. Put the PDFs in data/catalog/pdfs/ and run  python ingest.py  first.")
    made = 0
    for key, label in vocab["addresses"].items():
        if key in ("stress_support", "general_nutrition"):
            continue
        if key in cards and not (("--force" in args) and not cards[key].get("approved")):
            continue
        card = build_card(store, key, label)
        if card["chunks_found"]:
            cards[key] = card
            made += 1
    doc["_note"] = ("Evidence cards. Drafted by build_cards.py from the research PDFs; a pharmacist must review each card "
                    "and set approved to true before any product can be shown for that nutrient (safety_policy.json: evidence_cards_require_approval).")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {made} draft card(s) to {path} ({len(cards)} in total). Review them, then:  python build_cards.py --approve iron,zinc --by \"Dr Name\"")
    print("See them with  python build_cards.py --list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
