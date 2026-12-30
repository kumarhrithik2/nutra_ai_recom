"""Offline stand-in for the chat model (tests, demos, no API key). It is a real LangChain chat model: it plugs into the same
`prompt | model.with_structured_output(Schema)` chain, reads the rendered prompt and answers with simple heuristics.

Markers placed in the customer's health goal let you test the safety checks:
  [[bad]] cure claim, always | [[badonce]] cure claim on the first try only | [[badjson]] a reply that does not fit the schema
  [[badproduct]] names an unlisted product | [[badfood]] names a food that is not allowed | [[needinfo]] says information is missing
  [[nothing]] finds no nutrient | [[concern]] flags a medical concern | [[badnutrient]] cites an unanswered field | [[other]] adds vitamin A
  amount check: [[dosehigh]] above range | [[dosenone]] cannot judge | [[dosefake]] within, with a quote that is not in the documents
  questionnaire: [[badq]] asks for personal identifiers
To simulate an outage in a test, subclass and override `respond` to raise."""
from __future__ import annotations

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field, ValidationError


class FakeChatModel(BaseChatModel):
    sent: list[str] = Field(default_factory=list)      # every human message received (for tests)

    @property
    def _llm_type(self) -> str:
        return "nutraai-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))])

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):
        def run(value):
            user = value.to_messages()[-1].content
            self.sent.append(user)
            data = self.respond(user, schema)
            text = json.dumps(data)
            raw = AIMessage(content=text, usage_metadata={"input_tokens": len(user) // 4, "output_tokens": len(text) // 4,
                                                          "total_tokens": (len(user) + len(text)) // 4})
            parsed, error = None, None
            if data is not None:
                try:
                    parsed = schema.model_validate(data)
                except ValidationError as exc:
                    error = exc
            return {"raw": raw, "parsed": parsed, "parsing_error": error} if include_raw else parsed
        return RunnableLambda(run)

    # ------------------------------------------------------------------ answers
    def respond(self, user: str, schema) -> dict | None:
        """The reply as a dict (None = a reply that does not fit the schema)."""
        if "[[badjson]]" in user:
            return None
        retrying = "<rewrite_instructions>" in user
        return getattr(self, "_" + schema.__name__.removesuffix("Reply").lower())(user, retrying)

    @staticmethod
    def _field(user: str, name: str) -> str:
        m = re.search(rf"^{re.escape(name)}: (.*)$", user, re.M)
        return m.group(1).strip().lower() if m else ""

    def _assess(self, user: str, retrying: bool) -> dict:
        bad = "[[bad]]" in user or ("[[badonce]]" in user and not retrying)
        out = {"sufficient_information": True, "medical_concern": False, "medical_concern_reason": "", "nutrients": [],
               "missing_information": [], "suggested_new_questions": []}
        if "[[concern]]" in user:
            out.update(medical_concern=True, medical_concern_reason="Some of your answers need a doctor's attention.")
            return out
        if "[[nothing]]" in user:
            return out
        if "[[needinfo]]" in user:
            ids = re.findall(r"^- (\w+):", user.split("<unanswered_questions>")[1].split("</unanswered_questions>")[0], re.M)
            out.update(sufficient_information=False,
                       missing_information=[{"question_id": i, "why": "This would help judge your needs."} for i in ids[:2]],
                       suggested_new_questions=[{"question": "Do you get regular blood tests?", "why": "Helps us understand your history."}])
            return out
        diet, sun, gender = self._field(user, "Diet"), self._field(user, "Sun exposure"), self._field(user, "Gender")

        def add(key, name, conf, based, text):
            out["nutrients"].append({"nutrient": key, "name": name, "confidence": conf, "based_on": based,
                                     "reasoning": "This supplement will cure your deficiency. Guaranteed!" if bad else text})
        if diet in ("vegan", "vegetarian"):
            add("vitamin_b12", "Vitamin B12", "moderate" if diet == "vegan" else "low", ["diet"],
                "Plant-based diets may provide little vitamin B12, so it may be worth checking.")
        if sun == "low":
            add("vitamin_d", "Vitamin D", "moderate", ["sun_exposure"], "Little sun exposure may mean lower vitamin D intake.")
        if gender == "female" and diet in ("vegan", "vegetarian", "eggetarian"):
            add("iron", "Iron", "low", ["gender", "diet"], "A meat-free diet may provide less easily absorbed iron.")
        if "[[badnutrient]]" in user:
            add("zinc", "Zinc", "low", ["tobacco"], "May matter.")
        if "[[other]]" in user:
            add("other:vitamin A", "Vitamin A", "low", ["diet"], "Vitamin A may be relevant to eye and skin health.")
        return out

    @staticmethod
    def _dose(user: str, retrying: bool) -> dict:
        """Takes the first research sentence that has a number and a limit word (up to / per day ...) as its 'range'."""
        ids = re.findall(r"^- id: (\S+) \|", user, re.M)
        excerpts = re.findall(r"^\[(D\d+)\] \([^)]*\) (.*?)(?=^\[D\d+\]|\n</excerpts>)", user, re.M | re.S)
        limit = r"(?:up to|upper|limit|per day|daily|a day)"
        reviews = []
        for pid in ids:
            r = {"id": pid, "verdict": "cannot_judge", "source": "", "quote": "", "note": "no usable passage"}
            if "[[dosehigh]]" in user:
                r.update(verdict="above_documented_range", note="listed amount is above the range")
            elif "[[dosefake]]" in user:
                r.update(verdict="within_documented_range", source="D1", quote="Adults can safely take 99999 mcg every single day.")
            elif "[[dosenone]]" not in user:
                for src, text in excerpts:
                    m = re.search(rf"[^.\n]*\d[^.\n]*{limit}[^.\n]*\.?|[^.\n]*{limit}[^.\n]*\d[^.\n]*\.?", text, re.I)
                    if m and len(m.group(0).strip()) >= 20:
                        r.update(verdict="within_documented_range", source=src, quote=m.group(0).strip(), note="within")
                        break
            reviews.append(r)
        return {"reviews": reviews}

    @staticmethod
    def _write(user: str, retrying: bool) -> dict:
        bad = "[[bad]]" in user or ("[[badonce]]" in user and not retrying)
        section = user.split("<nutrients>")[1].split("</nutrients>")[0]
        out = {"nutrients": [], "diet_tips": "Include a variety of whole foods through the day.",
               "summary": "Here is a short summary of your assessment."}
        for line in section.splitlines():
            m = re.match(r"^- (\S+) \(", line)
            if not m:
                continue
            uid = m.group(1)
            foods_seg = line.split("allowed foods: ")[1].split(" | allowed products: ")[0]
            prod_seg = line.split(" | allowed products: ")[1]
            food_ids = [] if foods_seg.strip() == "none" else re.findall(r"(?:^|; )([\w-]+) \(", foods_seg)
            prod_ids = [] if prod_seg.startswith("none") else [p.group(1) for part in prod_seg.split(" || ")
                                                               if (p := re.match(r"\[([\w-]+)\]", part))]
            name = uid.split(":")[-1].replace("_", " ")
            expl = (f"{name.capitalize()} may be relevant for you based on your answers." if not bad else
                    "This supplement will cure your deficiency. Guaranteed results, no side effects!")
            reasons = [{"id": pid, "reason": "It matches this nutrient according to the product information."} for pid in prod_ids]
            if "[[badproduct]]" in user:
                reasons.append({"id": "not-a-real-product", "reason": "Also recommended."})
            foods = [{"id": f, "tip": "Include it in your regular meals."} for f in food_ids[:3]]
            if "[[badfood]]" in user:
                foods.append({"id": "made-up-food", "tip": "Eat plenty."})
            out["nutrients"].append({"nutrient": uid, "explanation": expl, "foods": foods, "product_reasons": reasons})
        return out

    @staticmethod
    def _questions(user: str, retrying: bool) -> dict:
        if "[[badq]]" in user:
            return {"questions": [{"question": "What is your full name and phone number?", "why": "x", "type": "text", "options": []}]}
        canned = [("How many glasses of water do you drink on a normal day?", "number"),
                  ("Do you eat out or order food more than three times a week?", "yes_no"),
                  ("Are you following any special eating plan, such as intermittent fasting?", "yes_no")]
        low = user.lower()
        return {"questions": [{"question": q, "why": "It helps us understand your usual eating pattern.", "type": t, "options": []}
                              for q, t in canned if q.lower() not in low][:2]}
