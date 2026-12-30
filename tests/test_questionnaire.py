"""The optional general questionnaire is standalone: no assessment / labs / recommender / store imports, and removable."""
import re
from pathlib import Path

import general_questionnaire as G
from conftest import make_bot, sample
from llm import LLMError
from fake_llm import FakeChatModel


def Q(**kw):
    return G.GeneralQuestionnaire(model=FakeChatModel(), **kw)


def test_module_does_not_depend_on_the_assessment_labs_or_recommender():
    src = Path(G.__file__).read_text(encoding="utf-8")
    imports = set(re.findall(r"^(?:from|import)\s+([\w.]+)", src, re.M))
    assert not imports & {"assessment", "labs", "recommender", "store", "safety", "evidence", "foods", "prompts"}
    for f in Path(G.__file__).parent.glob("*.py"):                      # and nothing but the CLI imports it (try / except)
        if f.name not in ("general_questionnaire.py", "ask.py"):
            assert "general_questionnaire" not in f.read_text(encoding="utf-8"), f.name


def test_asks_useful_questions_and_never_repeats_or_asks_identifiers():
    first = Q().next_questions({"diet": "vegan"}, "more energy")
    assert first["status"] == "ok" and 0 < len(first["questions"]) <= 5
    assert all(q["type"] in G.TYPES and q["why"] for q in first["questions"])
    answered = [{"question": q["question"], "answer": "yes"} for q in first["questions"]]
    second = Q().next_questions({"diet": "vegan"}, "", answered)
    assert not {q["question"] for q in second["questions"]} & {q["question"] for q in first["questions"]}
    bad = Q().next_questions({"diet": "vegan"}, "x [[badq]]")             # asks for name + phone, every time
    assert bad["status"] == "unavailable" and bad["questions"] == []
    assert Q().next_questions({}, "x [[badjson]]")["status"] == "unavailable"


def test_model_outage_is_reported():
    class Down(FakeChatModel):
        def respond(self, user, schema):
            raise LLMError("down")
    r = G.GeneralQuestionnaire(model=Down()).next_questions({})
    assert r["status"] == "unavailable" and r["questions"] == []


def test_terminal_runner_collects_answers_and_stops_when_all_skipped():
    answers = iter(["8", "no", "", "", "", ""])
    qa = G.run_terminal({"diet": "vegan"}, rounds=2, input_fn=lambda _: next(answers), questionnaire=Q())
    assert [x["answer"] for x in qa] == ["8", "no"]
    assert G.run_terminal({}, rounds=2, input_fn=lambda _: "", questionnaire=Q()) == []      # skipping everything ends it


def test_recommender_uses_extra_answers_only_as_extra_context():
    bot, spy = make_bot()
    base = bot.assess(sample("vegan_desk"))
    extra = [{"question": "How much water do you drink?", "answer": "about 8 glasses"}, {"question": "x", "answer": ""}]
    r = bot.assess(sample("vegan_desk", extra_answers=extra))
    assert r["status"] == "ok" and [f["nutrient"] for f in r["general"]] == [f["nutrient"] for f in base["general"]]
    sent = "".join(spy.sent)
    assert "How much water do you drink? -> about 8 glasses" in sent and sent.count("-> about 8 glasses") >= 2
    assert bot.assess(sample("vegan_desk", extra_answers="junk"))["status"] == "ok"       # wrong shape is ignored
    assert bot.assess(sample("vegan_desk", extra_answers=[{"question": "q", "answer": "I have chest pain"}]))["status"] == "emergency"
