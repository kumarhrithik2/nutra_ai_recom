"""Run one assessment from a JSON file.   python assess.py data/samples/vegan_desk.json [--json]"""
import json
import sys

from recommender import Recommender

CASES = {"product_option": "product option to discuss with a doctor",
         "food_only": "food guidance only",
         "no_product": "no suitable NutraAI product",
         "safety_concern": "product withheld - possible safety concern",
         "condition_hold": "no diet or product advice - see a doctor first",
         "lab_info": "lab result"}


def show_item(f: dict) -> None:
    kb = "company research" if f["knowledge_basis"] == "company_research" else "general nutrition knowledge"
    conf = f"{f['confidence']} confidence, " if f["confidence"] != "n/a" else ""
    print(f"== {f['label']}  [{conf}{CASES[f['case']]}]")
    print(f"   {f['explanation']}")
    if f["case"] != "lab_info":
        print(f"   Basis: {kb}" + (f" ({'; '.join(f['research_refs'][:3])})" if f["research_refs"] else "") +
              (f"; your answers: {', '.join(x.replace('_', ' ') for x in f['basis'])}" if f["basis"] else ""))
    if f.get("matched_risk_factors"):
        print("   Research risk factors that match your answers: " + "; ".join(f["matched_risk_factors"]))
    if f.get("no_product_reason") and not f["products"]:
        print(f"   No product shown: {f['no_product_reason']}")
    if f["foods"]:
        print("   Foods to focus on:" + (f"  ({f['foods_note']})" if f.get("foods_note") else ""))
        for x in f["foods"]:
            print(f"     - {x['name']}: {x['tip']}")
    for p in f["products"]:
        print(f"   -> Option: {p['name']} {'(₹' + str(p['price_inr']) + ')' if p['price_inr'] is not None else ''}: {p['why']}")
        if p.get("amount_check"):
            print(f"      {p['amount_check']}")
        for c in p["cautions"]:
            print(f"      caution: {c}")
    if f["note"]:
        print(f"      {f['note']}")
    for x in f["not_suggested"]:
        print(f"   (not suggested: {x['name']} - {'; '.join(x['reasons'])})")
    print(f"   Doctor: {f['doctor_advice']}\n")


def show(r: dict, cost: float) -> None:
    st = r["status"]
    if st == "invalid":
        print("INVALID FORM:")
        for e in r["errors"]:
            print(f"  - {e['field']}: {e['message']}")
        return
    if st in ("emergency", "refused"):
        print(f"[{st.upper()}] {r['message']}")
        return
    if st == "unavailable":
        print(r["message"])
        return
    if st == "consult_doctor":
        print(r["message"])
        if r.get("reason"):
            print(f"({r['reason']})")
    elif st == "needs_more_information":
        print(r["message"])
    elif st == "no_needs_found":
        print(r["summary"])
    else:
        print(f"STATUS: {st}" + ("  (safe fallback text, the AI text was not used)" if st == "fallback" else
                                "  (the AI analysis could not be completed: general food advice only)" if st == "foods_only" else ""))
        print(f"\nSummary: {r['summary']}\n")
        if r.get("recommended_products"):
            print("RECOMMENDED PRODUCTS (the fewest products that cover your needs)")
            for p in r["recommended_products"]:
                price = f"  Rs {p['price_inr']}" if p.get("price_inr") is not None else ""
                print(f"  * {p['name']}{price}\n      covers: {', '.join(p['covers'])}")
                for c in p["cautions"]:
                    print(f"      caution: {c}")
            print()
        print("GENERAL ASSESSMENT (from your answers, no lab report needed)\n")
        for f in r["general"]:
            show_item(f)
        if r["diet_tips"]:
            print(f"Eating tips: {r['diet_tips']}\n")
        if r["lab_supported"]:
            print("LABORATORY-SUPPORTED ASSESSMENT (from the lab values you entered)\n")
            for f in r["lab_supported"]:
                show_item(f)
    if r["questions_to_improve"]:
        print("To improve this assessment, please answer:")
        for q in r["questions_to_improve"]:
            print(f"  - {q['text']}  ({q['why']})")
    if r["suggested_questions"]:
        print("\nQuestions the AI suggests adding to the form (saved to data/suggested_questions.jsonl):")
        for q in r["suggested_questions"]:
            print(f"  - {q['question']}  ({q['why']})")
    for n in r["notes"]:
        print(f"NOTE: {n}")
    print(f"\n{r['disclaimer']}")
    m = r["meta"]
    if m.get("error") or m.get("assess_problems"):
        print("\n[why the AI step was incomplete: " + "; ".join(x for x in [m.get("error", "")] + list(m.get("assess_problems", [])) if x)[:600] + "]")
    print(f"\n[model calls={m['llm_calls']} retried={m['retried']} tokens in={m['input_tokens']} out={m['output_tokens']} "
          f"cost~${cost:.5f} | products sent to model: {m['shortlisted_product_ids']} | catalogue v{m['catalog_version']}]")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python assess.py <form.json> [--json]")
    form = json.load(open(sys.argv[1], encoding="utf-8"))
    bot = Recommender()
    if bot.store.stats()["products"] == 0:
        sys.exit("The catalogue is empty. Run:  python ingest.py")
    result = bot.assess(form)
    if "--json" in sys.argv:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        show(result, bot.cost_usd(result))


if __name__ == "__main__":
    main()
