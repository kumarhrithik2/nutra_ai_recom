"""The customer assessment form: validation and clean-up.

parse_assessment(raw) turns whatever the website sends into one clean dictionary, or raises
AssessmentError listing every problem at once. Optional fields (height, weight, sun exposure,
pregnancy/breastfeeding) may be left out. Nothing here ever holds a name, phone, email or address.
"""
from __future__ import annotations

import re

GENDERS = {"male", "female", "other", "prefer_not_to_say"}
WORK_TYPES = {"desk", "field", "student", "homemaker", "retired"}
SUN = {"low", "medium", "high"}
DIETS = {"vegetarian", "vegan", "eggetarian", "non_vegetarian"}
HISTORY = {"diabetes", "thyroid", "blood_pressure", "heart", "kidney", "liver", "pcos", "other", "none", "unknown"}
ALLERGIES = {"nuts", "soy", "dairy", "gluten", "fish", "shellfish", "other", "none", "unknown"}
PAST_DEFICIENCIES = {"vitamin_d", "vitamin_b12", "iron", "calcium", "folate", "magnesium", "zinc", "vitamin_c",
                     "vitamin_a", "protein", "other", "none", "unknown"}
FREQ = {"daily", "few_times_week", "rarely", "never"}
ALCOHOL = {"none", "occasional", "regular"}
YES_NO = {"yes", "no"}
MEDICINE_TYPES = {"metformin", "acid_reducers", "diuretics", "thyroid_medicine", "anticonvulsants", "statins",
                  "blood_pressure_medicine", "other", "none"}
DIGESTIVE = {"lactose_intolerance", "coeliac", "chronic_diarrhoea", "stomach_surgery", "none"}
SYMPTOMS = {"tiredness", "hair_loss", "brittle_nails", "tingling_numbness", "muscle_cramps", "mouth_ulcers",
            "easy_bruising", "frequent_infections", "bone_joint_pain", "pale_skin", "none"}
# every answer the AI may cite as the basis of a finding
PROFILE_FIELDS = ["age", "gender", "height_cm", "weight_kg", "work_type", "sleep_hours", "exercise_days", "stress_level",
                  "sun_exposure", "diet", "health_goal", "health_history", "regular_medicines", "allergies",
                  "past_deficiencies", "pregnant_or_breastfeeding", "dairy_intake", "egg_intake", "fish_meat_intake",
                  "greens_pulses_intake", "fruit_veg_intake", "tea_coffee_with_meals", "alcohol", "tobacco",
                  "heavy_periods", "medicine_types", "current_supplements", "digestive_issues", "symptoms", "extra_answers"]
YES_NO_UNKNOWN = {"yes", "no", "unknown"}
ALIASES = {"i_dont_know": "unknown", "dont_know": "unknown", "not_sure": "unknown", "idk": "unknown",
           "nonveg": "non_vegetarian", "non_veg": "non_vegetarian", "bp": "blood_pressure",
           "high_blood_pressure": "blood_pressure", "b12": "vitamin_b12", "vitamin_b_12": "vitamin_b12",
           "no_deficiency": "none", "nil": "none"}
MAX_GOAL_CHARS = 300


class AssessmentError(ValueError):
    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))
        self.errors = errors


def _norm(value) -> str:
    """'I don't know' -> 'unknown', 'Blood Pressure' -> 'blood_pressure', ..."""
    s = re.sub(r"[^a-z0-9]+", "_", str(value).lower().replace("'", "").replace("’", "")).strip("_")
    return ALIASES.get(s, s)


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, (list, tuple)) and not v)


def sanitize_text(text, limit: int = MAX_GOAL_CHARS) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text))
    return " ".join(text.split())[:limit]


def parse_assessment(raw: dict) -> dict:
    errors: list[dict] = []

    def err(field, message):
        errors.append({"field": field, "message": message})

    def number(field, lo, hi, required, integer=False):
        v = raw.get(field)
        if _blank(v):
            if required:
                err(field, "This field is required.")
            return None
        try:
            n = float(v)
        except (TypeError, ValueError):
            err(field, "Must be a number.")
            return None
        if not lo <= n <= hi:
            err(field, f"Must be between {lo} and {hi}.")
            return None
        return int(n) if integer or n == int(n) else n

    def multi_opt(field, allowed):
        v = raw.get(field)
        if _blank(v):
            return []
        items = v if isinstance(v, (list, tuple)) else [v]
        out = []
        for item in items:
            n = _norm(item)
            if n not in allowed:
                err(field, f"'{item}' is not a valid option.")
            elif n not in out:
                out.append(n)
        if "none" in out and len(out) > 1:
            err(field, "'None' cannot be combined with other options.")
        return out

    def choice(field, allowed, required):
        v = raw.get(field)
        if _blank(v):
            if required:
                err(field, "This field is required.")
            return None
        n = _norm(v)
        if n not in allowed:
            err(field, f"Must be one of: {', '.join(sorted(allowed))}.")
            return None
        return n

    def multi(field, allowed):
        v = raw.get(field)
        if _blank(v):
            err(field, "Select at least one option (use 'None' or 'I don't know' if nothing applies).")
            return []
        items = v if isinstance(v, (list, tuple)) else [v]
        out = []
        for item in items:
            n = _norm(item)
            if n not in allowed:
                err(field, f"'{item}' is not a valid option.")
            elif n not in out:
                out.append(n)
        if ("none" in out or "unknown" in out) and len(out) > 1:
            err(field, "'None' and 'I don't know' cannot be combined with other options.")
        return out

    a = {
        "age": number("age", 1, 120, True, integer=True),
        "gender": choice("gender", GENDERS, True),
        "height_cm": number("height_cm", 50, 250, False),
        "weight_kg": number("weight_kg", 10, 400, False),
        "work_type": choice("work_type", WORK_TYPES, True),
        "sleep_hours": number("sleep_hours", 0, 24, True),
        "exercise_days": number("exercise_days", 0, 7, True, integer=True),
        "stress_level": number("stress_level", 1, 5, True, integer=True),
        "sun_exposure": choice("sun_exposure", SUN, False),
        "diet": choice("diet", DIETS, True),
        "health_goal": sanitize_text(raw.get("health_goal") or ""),
        "health_history": multi("health_history", HISTORY),
        "regular_medicines": choice("regular_medicines", YES_NO_UNKNOWN, True),
        "blood_thinners": choice("blood_thinners", YES_NO_UNKNOWN, False),
        "allergies": multi("allergies", ALLERGIES),
        "past_deficiencies": multi("past_deficiencies", PAST_DEFICIENCIES),
        "pregnant_or_breastfeeding": choice("pregnant_or_breastfeeding", YES_NO_UNKNOWN, False),
        # optional extras: all may be left out, the AI asks for the ones it needs
        "dairy_intake": choice("dairy_intake", FREQ, False),
        "egg_intake": choice("egg_intake", FREQ, False),
        "fish_meat_intake": choice("fish_meat_intake", FREQ, False),
        "greens_pulses_intake": choice("greens_pulses_intake", FREQ, False),
        "fruit_veg_intake": choice("fruit_veg_intake", FREQ, False),
        "tea_coffee_with_meals": choice("tea_coffee_with_meals", YES_NO, False),
        "alcohol": choice("alcohol", ALCOHOL, False),
        "tobacco": choice("tobacco", YES_NO, False),
        "heavy_periods": choice("heavy_periods", YES_NO, False),
        "medicine_types": multi_opt("medicine_types", MEDICINE_TYPES),
        "current_supplements": sanitize_text(raw.get("current_supplements") or "", 200),
        "digestive_issues": multi_opt("digestive_issues", DIGESTIVE),
        "symptoms": multi_opt("symptoms", SYMPTOMS),
    }
    # Optional lab report values, kept apart from the general assessment. Each value comes WITH the reference range
    # printed on the customer's own report, e.g. {"vitamin_d": {"value": 12, "unit": "ng/mL", "ref_low": 30, "ref_high": 100}}
    a["lab_results"] = {}
    labs = raw.get("lab_results")
    if isinstance(labs, dict):
        for key, item in labs.items():
            k = _norm(key)
            try:
                if not isinstance(item, dict):
                    raise ValueError("give value, ref_low and/or ref_high")
                if _blank(item.get("value")):
                    continue
                num = lambda x: None if _blank(x) else float(x)
                entry = {"value": float(item["value"]), "unit": sanitize_text(item.get("unit") or "", 20),
                         "ref_low": num(item.get("ref_low")), "ref_high": num(item.get("ref_high"))}
                if entry["ref_low"] is None and entry["ref_high"] is None:
                    raise ValueError("the reference range from the report (ref_low and/or ref_high) is needed")
                a["lab_results"][k] = entry
            except (TypeError, ValueError) as exc:
                err("lab_results", f"'{key}': {exc}.")
    elif not _blank(labs):
        err("lab_results", "Lab values must be given as test name -> {value, unit, ref_low, ref_high}.")
    if not a["health_goal"]:
        err("health_goal", "Please tell us your health goal.")
    if a["regular_medicines"] == "no":
        a["blood_thinners"] = "no"
    elif a["regular_medicines"] in ("yes", "unknown") and a["blood_thinners"] is None:
        err("blood_thinners", "Please answer the blood-thinner question (Yes / No / I don't know).")
    if errors:
        raise AssessmentError(errors)
    return a


def label(value: str) -> str:
    return "I don't know" if value == "unknown" else value.replace("_", " ")


def profile_text(a: dict) -> str:
    """The de-identified profile that goes into the prompt (only answers the customer gave)."""
    lines = [f"Age: {a['age']}", f"Gender: {label(a['gender'])}"]
    if a["height_cm"] is not None:
        lines.append(f"Height: {a['height_cm']} cm")
    if a["weight_kg"] is not None:
        lines.append(f"Weight: {a['weight_kg']} kg")
    lines += [f"Work type: {a['work_type']}", f"Sleep per night: {a['sleep_hours']} hours",
              f"Exercise days per week: {a['exercise_days']}", f"Stress level (1-5): {a['stress_level']}"]
    if a["sun_exposure"]:
        lines.append(f"Sun exposure: {a['sun_exposure']}")
    lines += [f"Diet: {label(a['diet'])}", f"Health goal (customer's own words): {a['health_goal']}",
              "Health history: " + ", ".join(label(x) for x in a["health_history"]),
              f"Regular medicines: {label(a['regular_medicines'])}",
              f"Takes blood thinners: {label(a['blood_thinners'] or 'no')}",
              "Allergies: " + ", ".join(label(x) for x in a["allergies"]),
              "Past deficiencies reported by the customer: " + ", ".join(label(x) for x in a["past_deficiencies"])]
    if a["pregnant_or_breastfeeding"]:
        lines.append(f"Pregnant or breastfeeding: {label(a['pregnant_or_breastfeeding'])}")
    extras = [("dairy_intake", "Milk/curd/paneer"), ("egg_intake", "Eggs"), ("fish_meat_intake", "Fish/chicken/meat"),
              ("greens_pulses_intake", "Dals, beans, leafy greens"), ("fruit_veg_intake", "Fruit and vegetables"),
              ("tea_coffee_with_meals", "Tea/coffee with meals"), ("alcohol", "Alcohol"), ("tobacco", "Tobacco"),
              ("heavy_periods", "Heavy periods")]
    for key, name in extras:
        if a.get(key):
            lines.append(f"{name}: {label(a[key])}")
    for key, name in (("medicine_types", "Kinds of regular medicine"), ("digestive_issues", "Digestive conditions"),
                      ("symptoms", "Symptoms often noticed")):
        if a.get(key):
            lines.append(f"{name}: " + ", ".join(label(x) for x in a[key]))
    if a.get("current_supplements"):
        lines.append(f"Supplements already taken (customer's words): {a['current_supplements']}")
    return "\n".join(lines)


def is_answered(a: dict, field: str) -> bool:
    v = a.get(field)
    if v in (None, "", [], {}):
        return False
    if isinstance(v, list) and all(isinstance(x, str) for x in v) and set(v) <= {"unknown"}:
        return False
    return True
