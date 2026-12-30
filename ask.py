"""Answer the questions in the terminal and get your assessment.   python ask.py
(Press Enter to skip an optional question. Type  quit  at any time to stop.)"""
import sys

import assessment as A
try:                                   # optional feature: delete general_questionnaire.py to remove it
    import general_questionnaire as gq
except ImportError:
    gq = None
from assess import show
from recommender import Recommender


def pick(text, options, required=True, multi=False):
    """Ask until the answer is valid for this one field (checked by the real form validator)."""
    hint = "/".join(sorted(options, key=lambda o: o))
    while True:
        raw = input(f"{text}\n  options: {hint}" + ("  (several: separate with commas)" if multi else "") +
                    ("" if required else "  [Enter to skip]") + "\n  > ").strip()
        if raw.lower() == "quit":
            sys.exit(0)
        if not raw and not required:
            return None
        if not raw:
            print("  This one is required.")
            continue
        items = [x.strip() for x in raw.split(",")] if multi else raw
        return items


def number(text, required=True):
    while True:
        raw = input(f"{text}" + ("" if required else "  [Enter to skip]") + "\n  > ").strip()
        if raw.lower() == "quit":
            sys.exit(0)
        if not raw and not required:
            return None
        try:
            float(raw)
            return raw
        except ValueError:
            print("  Please type a number.")


def ask_bank(q):
    """One question from data/questions.json (an extra question the AI asked for)."""
    if q.get("number"):
        return number(q["text"], required=False)
    if q.get("text_answer"):
        raw = input(f"{q['text']}  [Enter to skip]\n  > ").strip()
        return raw or None
    return pick(q["text"], q["options"], required=False, multi=bool(q.get("multi")))


def main():
    form = {}
    form["age"] = number("1. Age (years)")
    form["gender"] = pick("2. Gender", A.GENDERS)
    form["height_cm"] = number("3. Height in cm", required=False)
    form["weight_kg"] = number("4. Weight in kg", required=False)
    form["work_type"] = pick("5. Work type", A.WORK_TYPES)
    form["sleep_hours"] = number("6. Sleep hours per night")
    form["exercise_days"] = number("7. Exercise days per week (0-7)")
    form["stress_level"] = number("8. Stress level (1 = low, 5 = high)")
    form["sun_exposure"] = pick("9. Sun exposure", A.SUN, required=False)
    form["diet"] = pick("10. Diet", A.DIETS)
    form["health_goal"] = input("11. Your health goal, in your own words\n  > ").strip()
    form["health_history"] = pick("12. Health history", A.HISTORY, multi=True)
    form["regular_medicines"] = pick("13. Do you take regular medicines?", A.YES_NO_UNKNOWN)
    if form["regular_medicines"] != "no":
        form["blood_thinners"] = pick("    Do you take blood thinners?", A.YES_NO_UNKNOWN)
    form["allergies"] = pick("14. Allergies", A.ALLERGIES, multi=True)
    form["past_deficiencies"] = pick("15. Deficiencies you have had before", A.PAST_DEFICIENCIES, multi=True)
    form["pregnant_or_breastfeeding"] = pick("16. Pregnant or breastfeeding?", A.YES_NO_UNKNOWN, required=False)
    labs = {}
    print("\nOptional: lab report values. Press Enter to skip. Type the reference range printed on YOUR report.")
    for key, name, unit in (("vitamin_d", "Vitamin D", "ng/mL"), ("vitamin_b12", "Vitamin B12", "pg/mL"),
                            ("iron", "Ferritin", "ng/mL")):
        v = number(f"Lab value for {name} ({unit})", required=False)
        if v:
            lo = number(f"  Lowest normal value on your report ({unit})", required=False)
            hi = number(f"  Highest normal value on your report ({unit})", required=False)
            labs[key] = {"value": v, "unit": unit, "ref_low": lo, "ref_high": hi}
    form["lab_results"] = labs
    if gq:   # the AI may ask a few extra questions (kept apart from the labs)
        form["extra_answers"] = gq.run_terminal({k: v for k, v in form.items() if k != "lab_results"}, form["health_goal"])
    bot = Recommender()
    if bot.store.stats()["products"] == 0:
        sys.exit("The catalogue is empty. Run:  python ingest.py")
    result = bot.assess(form)
    for _ in range(2):   # the AI may ask for missing details: answer them and assess again
        qs = result.get("questions_to_improve") or []
        if not qs or result["status"] not in ("needs_more_information", "ok", "fallback"):
            break
        print("\nThe assessment would be better with a few more answers (Enter to skip any):")
        answered = 0
        for q in qs:
            bank = next(b for b in bot.bank if b["id"] == q["id"])
            ans = ask_bank(bank)
            if ans:
                form[bank["field"]] = ans
                answered += 1
        if not answered:
            break
        result = bot.assess(form)
    print("\n" + "=" * 70)
    show(result, bot.cost_usd(result))


if __name__ == "__main__":
    main()
