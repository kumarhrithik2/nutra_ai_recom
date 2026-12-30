import pytest

from assessment import AssessmentError, parse_assessment, profile_text
from conftest import sample


def test_required_only_form_is_accepted():
    a = parse_assessment(sample("minimal_required_only"))
    assert a["height_cm"] is None and a["weight_kg"] is None and a["sun_exposure"] is None
    assert a["health_history"] == ["unknown"] and a["blood_thinners"] == "unknown"


def test_labels_are_normalised():
    a = parse_assessment(sample("prior_b12_vegetarian"))
    assert a["work_type"] == "desk" and a["past_deficiencies"] == ["vitamin_b12", "vitamin_d"]
    assert parse_assessment(sample("vegan_desk", diet="Non-Vegetarian"))["diet"] == "non_vegetarian"


def test_all_problems_are_reported_together():
    with pytest.raises(AssessmentError) as exc:
        parse_assessment(sample("invalid"))
    fields = {e["field"] for e in exc.value.errors}
    assert {"age", "stress_level", "health_history", "health_goal", "blood_thinners"} <= fields


def test_none_cannot_be_combined_and_lists_cannot_be_empty():
    with pytest.raises(AssessmentError):
        parse_assessment(sample("vegan_desk", allergies=["None", "Soy"]))
    with pytest.raises(AssessmentError):
        parse_assessment(sample("vegan_desk", past_deficiencies=[]))
    assert parse_assessment(sample("vegan_desk", allergies=["Soy", "Other"]))["allergies"] == ["soy", "other"]


def test_blood_thinner_question_rules():
    assert parse_assessment(sample("vegan_desk"))["blood_thinners"] == "no"   # no medicines -> no blood thinners
    with pytest.raises(AssessmentError):
        parse_assessment(sample("vegan_desk", regular_medicines="Yes"))
    assert parse_assessment(sample("vegan_desk", regular_medicines="Yes", blood_thinners="I don't know"))["blood_thinners"] == "unknown"


def test_goal_text_is_cleaned_and_limited():
    a = parse_assessment(sample("vegan_desk", health_goal="line1\n\n\tline2 " + "x" * 500))
    assert "\n" not in a["health_goal"] and len(a["health_goal"]) <= 300


def test_profile_text_has_only_answers_no_identity():
    text = profile_text(parse_assessment(sample("prior_b12_vegetarian")))
    assert "Height: 172 cm" in text and "Sun exposure: high" in text
    assert "name" not in text.lower() and "email" not in text.lower()
