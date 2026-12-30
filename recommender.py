"""The whole assessment pipeline.  Recommender.assess(form_dict) -> result dict.

AI REASONS, CODE GUARDS.
  1  parse + validate the form; stop on emergency wording / prompt injection (no model call)
  2  Step A (AI): which nutrients may matter for this person, what information is missing   -> validated by code
  3  per nutrient (code): condition hold, safe candidate foods, product screening, company research lookup
  3b amount check (AI, optional, dose_review.py): reads ONLY the research passages; can hold a product back, never allow one
  4  Step B (AI): explanations, food tips (from the safe list only), product wording        -> validated + guardrails
  5  labs (optional, separate section): python compares value with the report's own range; never "confirmed"
  6  assemble. If the AI fails or breaks a rule, deterministic text is used instead.
"""
from __future__ import annotations

import datetime
import json
import re

import assessment as A
import bundle
import dose_review
import evidence as evidence_mod
import foods as foods_mod
import labs as labs_mod
import safety
from assessment import AssessmentError, parse_assessment, profile_text, sanitize_text
from config import Settings, get_settings
from embeddings import make_embedder
from guardrails import Guard
from llm import ask, make_model, with_feedback
from prompts import ASSESS_PROMPT, WRITE_PROMPT
from schemas import AssessReply, WriteReply
from store import CatalogStore

CONSULT_DOCTOR = "Please consult a doctor."
DISCLAIMER = ("This is educational information, not a diagnosis or medical advice. Supplements are not medicines "
              "and are not meant to treat or cure any disease.")
PRODUCT_NOTE = ("This product is an option to discuss with your doctor. It is not a treatment and is not "
                "medically necessary.")
NOT_MENU = {"stress_support", "general_nutrition"}


def _slug(v: str) -> str:
    return re.sub(r"[\s\-/]+", "_", str(v).strip().lower()).strip("_")


class Recommender:
    def __init__(self, settings: Settings | None = None, model=None, store: CatalogStore | None = None,
                 guard: Guard | None = None):
        self.s = settings or get_settings()
        self.vocab = json.loads(self.s.vocab_path.read_text(encoding="utf-8"))
        self.policy = safety.load_policy(self.s.safety_policy_path)
        self.nutrient_rules = safety.load_nutrient_rules(self.s.nutrient_safety_path)
        self.foods = foods_mod.load_foods(self.s.foods_path)
        self.cards = evidence_mod.load_cards(self.s.evidence_path)
        self.bank = json.loads(self.s.questions_path.read_text(encoding="utf-8"))["questions"]
        self.model = model or make_model(self.s)
        self.store = store or CatalogStore(self.s.db_path, make_embedder(self.s), self.vocab)
        self.labels = self.vocab["addresses"]
        self.alias = {}
        for key, names in self.vocab.get("nutrient_aliases", {}).items():
            self.alias[key] = key
            for n in names:
                self.alias[_slug(n)] = key
        if guard is None:
            config = json.loads(self.s.guard_rules_path.read_text(encoding="utf-8"))
            for rule in config["output_rules"]:
                if rule["type"] == "unlisted_product":
                    rule["known_products"] = self.store.known_product_names()
            guard = Guard(config)
        self.guard = guard
        self.alias_table = bundle.alias_table(self.vocab)
        self.reference = bundle.load_reference(self.s.reference_intakes_path)
        self._covers: dict[str, dict] = {}
        self._contained: dict[str, dict] = {}
        self._all_products: list[dict] = []

    def _index_products(self) -> None:
        """Per assessment: what each active product contains / can be offered for (from its ingredient lines)."""
        self._all_products = self.store.all_active_products()
        self._contained = {p["id"]: bundle.contained(p, self.alias_table) for p in self._all_products}
        self._covers = {p["id"]: bundle.covers(p, self.alias_table, self.reference) for p in self._all_products}

    def _over_limit(self, p: dict, key: str) -> str:
        """Confirmed upper limits are checked for the matched nutrient AND every other nutrient the product contains."""
        for k in dict.fromkeys([key, *self._contained.get(p["id"], {})]):
            flag = evidence_mod.dose_over_limit(p, k, self.cards.get(k), self.vocab)
            if flag:
                return flag
        return ""

    # ------------------------------------------------------------------ extra answers (optional general questionnaire)
    @staticmethod
    def _clean_extra(raw) -> list[dict]:
        """form['extra_answers'] = [{'question': ..., 'answer': ...}]: free text, cleaned and limited. Absent = nothing."""
        out = []
        for x in (raw if isinstance(raw, list) else [])[:10]:
            if isinstance(x, dict) and str(x.get("answer", "")).strip():
                out.append({"question": sanitize_text(x.get("question", ""), 200), "answer": sanitize_text(x["answer"], 300)})
        return out

    def _profile(self, a: dict) -> str:
        text = profile_text(a)
        extra = a.get("extra_answers") or []
        if extra:
            text += "\nAdditional information from the customer (their own answers to extra questions):\n" + \
                    "\n".join(f"- {x['question']} -> {x['answer']}" for x in extra)
        return text

    # ------------------------------------------------------------------ small helpers
    def _canonical(self, key: str, name: str) -> str:
        """Map the AI's nutrient key to a menu key when it clearly is one ('other:Vitamin A' -> vitamin_a)."""
        k = _slug(key.split(":", 1)[1] if key.startswith("other:") else key)
        k = self.alias.get(k) or self.alias.get(_slug(name)) or k
        return k if k in self.labels and k not in NOT_MENU else f"other:{_slug(name or k)}"

    def _unanswered(self, a: dict) -> list[dict]:
        return [q for q in self.bank if not A.is_answered(a, q["field"])]

    def _menu(self, coverage: set[str]) -> str:
        lines = []
        for k, v in self.labels.items():
            if k in NOT_MENU:
                continue
            card = self.cards.get(k)
            rf = "; ".join(x["text"][:90] for x in (card or {}).get("risk_factors", []) if x.get("match"))[:320]
            lines.append(f"- {k}: {v} [company research: {'yes' if k in coverage else 'no'}]"
                         + (f" | documented risk factors: {rf}" if rf else ""))
        return "\n".join(lines)

    @staticmethod
    def _qline(q: dict) -> str:
        opts = f" (options: {', '.join(q['options'])})" if q.get("options") else ""
        return f"- {q['id']}: {q['text']}{opts}"

    def _guard(self, texts: list[str], goal: str, context: str):
        v = self.guard.check_output("\n".join(t for t in texts if t), user_message=goal, context_text=context,
                                    has_context=True)
        return [x.message for x in v.blocking], [x.rule_id for x in v.blocking]

    # ------------------------------------------------------------------ Step A
    def _validate_assess(self, reply: AssessReply | None, a: dict, unanswered_ids: set[str]):
        """-> (assessment or None, problems).  A bad entry is DROPPED (and reported in problems) instead of rejecting the whole
        reply, so one slip by the AI never throws away the good nutrients.  The reply is already schema-valid (LangChain)."""
        data = reply.model_dump()
        raw = data["nutrients"]
        problems, nutrients, seen = [], [], set()
        ctx = self._profile(a) + "\n" + self._menu(set())
        for n in raw:
            if not isinstance(n, dict):
                problems.append("Every nutrient entry must be an object.")
                continue
            name = str(n.get("name", "")).strip()[:40]
            key = str(n.get("nutrient", "")).strip()
            if not key or not name:
                problems.append("Each nutrient needs 'nutrient' and 'name'.")
                continue
            if not (key in self.labels and key not in NOT_MENU) and not key.startswith("other:"):
                problems.append(f"'{key}' is not on the menu: use a menu key or 'other:<name>'.")
                continue
            if n.get("confidence") not in ("low", "moderate"):
                problems.append(f"confidence for '{key}' must be 'low' or 'moderate'.")
                continue
            based = n.get("based_on") if isinstance(n.get("based_on"), list) else []
            valid = [f for f in dict.fromkeys(based) if f in A.PROFILE_FIELDS and A.is_answered(a, f)]
            if not valid and A.is_answered(a, "extra_answers"):
                valid = ["extra_answers"]      # the AI reasoned from the customer's free-text extra answers
            if not valid:
                problems.append(f"'{key}' needs a based_on list of profile fields the customer answered (not {based}).")
                continue
            if not str(n.get("reasoning", "")).strip():
                problems.append(f"'{key}' needs a reasoning.")
                continue
            msgs, _ = self._guard([name + ". " + str(n["reasoning"]).strip()], a["health_goal"], ctx)
            if msgs:
                problems += [f"'{key}': {m}" for m in msgs]
                continue
            ck = self._canonical(key, name)
            if ck in seen:
                continue
            seen.add(ck)
            nutrients.append({"nutrient": ck, "name": name, "confidence": n["confidence"], "based_on": valid,
                              "reasoning": str(n["reasoning"]).strip()})

        def clean(entries, text_of, label):
            ok = []
            for e in entries:
                msgs, _ = self._guard([text_of(e)], a["health_goal"], ctx)
                if msgs:
                    problems.extend(f"{label}: {m}" for m in msgs)
                else:
                    ok.append(e)
            return ok
        missing = [{"question_id": m["question_id"], "why": str(m.get("why", "")).strip()}
                   for m in data.get("missing_information") or []
                   if isinstance(m, dict) and m.get("question_id") in unanswered_ids][:5]
        suggested = [{"question": str(q["question"]).strip()[:150], "why": str(q.get("why", "")).strip()[:150]}
                     for q in data.get("suggested_new_questions") or []
                     if isinstance(q, dict) and str(q.get("question", "")).strip()][:5]
        missing = clean(missing, lambda m: m["why"], "missing_information")
        suggested = clean(suggested, lambda q: q["question"] + " " + q["why"], "suggested_new_questions")
        concern = bool(data.get("medical_concern"))
        reason = str(data.get("medical_concern_reason", "")).strip()[:300]
        if reason and self._guard([reason], a["health_goal"], ctx)[0]:
            reason = "Some of your answers need a doctor's attention."
        return {"sufficient": bool(data.get("sufficient_information", True)), "concern": concern, "reason": reason,
                "nutrients": nutrients[: self.s.max_nutrients], "missing": missing, "suggested": suggested}, problems

    def _foods_only(self, a: dict, meta: dict) -> dict:
        """The AI step could not be completed: still give useful, safe food advice (no nutrient claims, no products)."""
        foods = foods_mod.general(a, self.foods, self.s.max_foods_per_nutrient + 3)
        it = {"nutrient": "general_nutrition", "label": "Balanced everyday foods", "confidence": "n/a", "reasoning": "", "basis": [],
              "source": "general", "case": "food_only", "candidate_foods": foods, "foods_general": True, "products": [],
              "not_suggested": [], "hold": [], "research": [], "knowledge_basis": "general_knowledge", "research_refs": [], "uid": "general"}
        r, _ = self._render(it, None, None)
        r["explanation"] = ("We could not complete the personalised analysis just now, so no specific nutrient is named. These everyday "
                            "foods fit your diet and answers and support balanced eating in general.")
        r["doctor_advice"] = ("If you have a health concern, such as pain or other symptoms, please speak to a doctor or dietitian. "
                              "You can also try the assessment again later.")
        r.pop("foods_note", None)
        return self._result("foods_only", meta, general=[r], summary=r["explanation"],
                            notes=self._notes(a, False), message=r["explanation"])

    def _log_suggestions(self, suggested: list[dict]):
        """The owner's to-do list of questions worth adding to the form (data/suggested_questions.jsonl)."""
        if not suggested:
            return
        path = self.s.suggestions_path
        path.parent.mkdir(parents=True, exist_ok=True)
        have = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    have.add(json.loads(line)["question"].lower())
                except (ValueError, KeyError):
                    pass
        with open(path, "a", encoding="utf-8") as f:
            for q in suggested:
                if q["question"].lower() not in have:
                    have.add(q["question"].lower())
                    f.write(json.dumps({"date": datetime.date.today().isoformat(), **q}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ per-nutrient plan (code decides)
    def _rank(self, items, query):
        if len(items) < 2:
            return items
        ids = [p["id"] for p, _ in items]
        best = {}
        for hit in self.store.search_chunks(query, k=20, product_ids=ids):
            for pid in hit["product_ids"]:
                best.setdefault(pid, len(best))
        return sorted(items, key=lambda it: best.get(it[0]["id"], 999))

    def _foods_for(self, item: dict, a: dict, key: str) -> None:
        """Safe foods for this nutrient; if our food list has none, everyday foods that fit the customer (labelled as general)."""
        item["candidate_foods"] = foods_mod.candidates(key, a, self.foods, self.s.max_foods_per_nutrient + 3)
        item["foods_general"] = False
        if not item["candidate_foods"]:
            item["candidate_foods"] = foods_mod.general(a, self.foods, self.s.max_foods_per_nutrient + 1)
            item["foods_general"] = bool(item["candidate_foods"])

    def _plan_item(self, a: dict, key: str, label: str, confidence: str, reasoning: str, basis: list[str],
                   source: str, coverage: set[str]) -> dict:
        item = {"nutrient": key, "label": label, "confidence": confidence, "reasoning": reasoning, "basis": basis,
                "source": source, "case": "food_only", "candidate_foods": [], "products": [], "not_suggested": [],
                "hold": [], "research": [], "knowledge_basis": "general_knowledge", "research_refs": []}
        if key not in self.labels:            # a nutrient outside our catalogue vocabulary: foods + knowledge only
            item["case"] = "no_product"
            item["no_product_reason"] = "we have no NutraAI product for this nutrient"
            self._foods_for(item, a, key)
            return item
        hold = safety.nutrient_hold(key, a, self.nutrient_rules, self.vocab)
        if hold:
            item.update(case="condition_hold", hold=hold)
            return item
        self._foods_for(item, a, key)
        candidates = self.store.products_addressing(key)
        if self.s.max_products_total:            # also products that contain a meaningful amount of this nutrient
            have = {p["id"] for p in candidates}
            candidates += [p for p in self._all_products if p["id"] not in have and key in self._covers.get(p["id"], {})]
        allowed, excluded = safety.screen(candidates, a, self.policy, self.vocab, self.nutrient_rules)
        card = self.cards.get(key)
        kept = []
        for p, d in allowed:                       # amount listed in the product vs the guide's upper intake
            flag = self._over_limit(p, key)
            if flag and self.policy.get("dose_over_limit", "exclude") == "exclude":
                d.reasons.append(flag)
                d.safety_flag = True
                excluded.append((p, d))
            else:
                if flag:
                    d.cautions.append(f"Pharmacist check: {flag}.")
                kept.append((p, d))
        allowed = kept
        item["not_suggested"] = [{"id": p["id"], "name": p["name"], "reasons": d.reasons} for p, d in excluded]
        gate = evidence_mod.gate(key, a, self.cards, self.policy, lab=(source == "lab"))
        item["evidence"] = gate
        if confidence != "moderate":
            item["case"] = "food_only"
        elif not gate["allowed"]:
            item["case"], item["no_product_reason"] = "no_product", gate["reason"]
        elif not candidates:
            item["case"], item["no_product_reason"] = "no_product", "the company has no product for this nutrient"
        elif not allowed:
            if any(d.safety_flag for _, d in excluded):
                item["case"] = "safety_concern"
            else:
                item["case"], item["no_product_reason"] = "no_product", "every matching product was ruled out by your answers"
        else:
            item["case"] = "product_option"
            ranked = self._rank(allowed, label)
            ranked = ranked[: 6 if self.s.max_products_total else self.s.max_products_per_need]
            item["products"] = [{"product": p, "cautions": d.cautions,
                                 "kind": self._covers.get(p["id"], {}).get(key, "listed")} for p, d in ranked]
        if key in coverage:
            seen = set()
            for hit in self.store.search_chunks(f"{label} risk factors food sources intake safety",
                                                k=self.s.research_per_item, kinds=["research"], nutrients=[key]):
                if hit["chunk_id"] not in seen:
                    seen.add(hit["chunk_id"])
                    item["research"].append(hit)
        if item["research"]:
            item["knowledge_basis"] = "company_research"
            item["research_refs"] = list(dict.fromkeys(h["ref"] for h in item["research"] if h.get("ref")))
        return item

    @staticmethod
    def _facts(p: dict, cautions: list[str], covers: list[str] | None = None) -> str:
        price = f" | price: ₹{p['price_inr']}" if p.get("price_inr") is not None else ""
        text = (f"[{p['id']}] {p['name']}{price} | serving: {p['serving']} | ingredients: {'; '.join(p['ingredients'])} "
                f"| intended use: {p['intended_use']}")
        if covers and len(covers) > 1:
            text += f" | one product covering these needs: {', '.join(covers)}"
        return text + (f" | cautions: {' '.join(cautions)}" if cautions else "")

    # ------------------------------------------------------------------ Step B
    def _write(self, a: dict, items: list[dict], meta: dict):
        live = [i for i in items if i["case"] != "condition_hold" and i["case"] != "lab_info"]
        if not live:
            return None
        lines, research, skeleton, ref_no = [], [], [], 0
        for it in live:
            fl = "; ".join(f"{f['id']} ({f['name']})" for f in it["candidate_foods"]) or "none"
            if it.get("foods_general"):
                fl += " [these are general healthy foods that fit the customer, NOT specific sources of this nutrient: do not claim they supply it]"
            prods = " || ".join(self._facts(x["product"], x["cautions"], x.get("covers")) for x in it["products"]) or "none"
            how = ("customer's lab value is below the range on their report" if it["source"] == "lab" else
                   f"based on: {', '.join(it['basis'])}")
            lines.append(f"- {it['uid']} ({it['label']}) | confidence: {it['confidence']} | {how} | reason: {it['reasoning']} | "
                         f"research risk factors matching this customer: {'; '.join((it.get('evidence') or {}).get('matched', [])) or 'none documented'} | "
                         f"company research: {'yes' if it['research'] else 'no (use general nutrition knowledge)'} | "
                         f"allowed foods: {fl} | allowed products: {prods}"
                         + (" | no product may be mentioned" if not it["products"] else ""))
            for h in it["research"]:
                ref_no += 1
                research.append(f"[R{ref_no}] ({it['label']}: {h['heading']}) {h['text']}")
            skeleton.append({"nutrient": it["uid"], "explanation": "", "foods": {},
                             "product_reasons": {x["product"]["id"]: "" for x in it["products"]},
                             "_allowed_foods": [f["id"] for f in it["candidate_foods"]]})
        sk = {"nutrients": skeleton}
        nutrients_text, research_text = "\n".join(lines), "\n".join(research)
        context = "\n".join([nutrients_text, research_text, self._profile(a)])

        def check(reply):
            data, problems = self._validate_write(reply, sk)
            if data:
                texts = [data["diet_tips"], data["summary"]]
                for n in data["nutrients"].values():
                    texts += [n["explanation"], *n["foods"].values(), *n["product_reasons"].values()]
                msgs, ids = self._guard(texts, a["health_goal"], context)
                if msgs:
                    meta["flags"] += ids
                    return None, msgs
            return data, problems
        out = with_feedback(lambda feedback: ask(self.model, WRITE_PROMPT, {
            "profile": self._profile(a), "nutrients": nutrients_text, "research": research_text or "(none)",
            "correction": feedback}, WriteReply, meta), check)
        meta["retried"] = meta["retried"] or out.retried
        if out.error:
            meta["error"] = out.error
        return out.result

    def _validate_write(self, reply: WriteReply, sk: dict):
        got = {n.nutrient: n for n in reply.nutrients}
        problems, out = [], {}
        for want in sk["nutrients"]:
            uid, n = want["nutrient"], got.get(want["nutrient"])
            if not n or not n.explanation.strip():
                problems.append(f"Missing explanation for '{uid}'.")
                continue
            foods = {f.id: f.tip for f in n.foods}
            bad = [f for f in foods if f not in want["_allowed_foods"]]
            if bad:
                problems.append(f"For '{uid}' foods may only be chosen from {want['_allowed_foods']}; remove {bad}.")
            if want["_allowed_foods"] and not foods:
                problems.append(f"Choose 2-4 foods for '{uid}' from {want['_allowed_foods']}.")
            if any(not v.strip() for v in foods.values()):
                problems.append(f"Every food for '{uid}' needs a short tip.")
            reasons = {r.id: r.reason for r in n.product_reasons}
            if set(reasons) != set(want["product_reasons"]) or any(not v.strip() for v in reasons.values()):
                problems.append(f"For '{uid}' product_reasons must have exactly these ids, each with text: {sorted(want['product_reasons'])}.")
            out[uid] = {"explanation": n.explanation.strip(),
                        "foods": {k: v.strip() for k, v in list(foods.items())[: self.s.max_foods_per_nutrient]},
                        "product_reasons": {k: v.strip() for k, v in reasons.items()}}
        if not reply.summary.strip():
            problems.append("The summary is empty.")
        if problems:
            return None, problems
        return {"nutrients": out, "diet_tips": reply.diet_tips.strip(), "summary": reply.summary.strip()}, []

    # ------------------------------------------------------------------ assembling
    def _doctor_advice(self, it: dict) -> str:
        label = it["label"]
        if it["case"] == "lab_info":
            return "Only a doctor can interpret your lab results."
        if it["case"] == "condition_hold":
            return (f"Because of your {', '.join(it['hold'])}, please speak to a doctor before changing your diet or "
                    f"using a supplement for {label}.")
        if it["case"] == "safety_concern":
            return (f"We are not showing a product for {label} because of a possible safety concern in your answers "
                    "(see below). Please consult a doctor or pharmacist.")
        if it["source"] == "lab":
            return (f"Your lab value looks low. Please show your report to a doctor, who can confirm whether this is a "
                    f"{label} deficiency and what to do about it.")
        return (f"Whether {label} really matters for you can only be shown by a doctor, usually with a blood test.")

    def _render(self, it: dict, written: dict | None, labinfo: dict | None) -> tuple[dict, bool]:
        w = (written or {}).get("nutrients", {}).get(it["uid"])
        cautions_seen = False
        foods = []
        general_foods = bool(it.get("foods_general"))
        if it["case"] != "condition_hold":
            chosen = (w or {}).get("foods")
            by_id = {f["id"]: f for f in it["candidate_foods"]}
            if chosen:
                foods = [{"id": k, "name": by_id[k]["name"], "tip": v} for k, v in chosen.items() if k in by_id]
            else:
                foods = [{"id": f["id"], "name": f["name"],
                          "tip": "A healthy everyday food that fits your diet." if general_foods else f"A natural source of {it['label'].lower()}."}
                         for f in it["candidate_foods"][:3]]
        products = []
        for x in it["products"]:
            p = x["product"]
            cautions_seen = cautions_seen or bool(x["cautions"])
            products.append({"id": p["id"], "name": p["name"], "covers": x.get("covers") or [it["label"]], "price_inr": p.get("price_inr"), "serving": p["serving"],
                             "why": ((w or {}).get("product_reasons") or {}).get(p["id"]) or f"Intended use: {p['intended_use']}",
                             "cautions": x["cautions"],
                             "amount_check": ("listed amounts checked against our research documents (" +
                                              it["dose_review"][p["id"]]["ref"] + ")") if (it.get("dose_review") or {}).get(p["id"]) else ""})
        if it["case"] == "condition_hold":
            expl = it["reasoning"]
        elif it["source"] == "lab":
            expl = ((w or {}).get("explanation") + " " if w else "") + it["reasoning"]
        else:
            expl = (w or {}).get("explanation") or it["reasoning"]
        out = {"nutrient": it["nutrient"], "label": it["label"], "confidence": it["confidence"], "case": it["case"],
               "basis": it["basis"], "knowledge_basis": it["knowledge_basis"], "research_refs": it["research_refs"],
               "explanation": expl.strip(), "foods": foods, "products": products, "not_suggested": it["not_suggested"],
               "note": PRODUCT_NOTE if products else "", "doctor_advice": self._doctor_advice(it)}
        if general_foods and foods:
            out["foods_note"] = (f"We do not have a specific food list for {it['label'].lower()}, so these are general healthy foods "
                                 "that fit your answers. A varied diet helps overall.")
        if it.get("no_product_reason"):
            out["no_product_reason"] = it["no_product_reason"]
        out["matched_risk_factors"] = (it.get("evidence") or {}).get("matched", [])
        return out, cautions_seen

    def _notes(self, a: dict, any_cautions: bool) -> list[str]:
        notes = []
        if a["age"] < self.policy.get("adult_age", 18):
            notes.append("You are under 18: please talk to a parent or guardian and a doctor before using any supplement.")
        unsure = [name for name, v in (("regular medicines", a["regular_medicines"]), ("blood thinners", a["blood_thinners"]),
                                       ("allergies", "unknown" if "unknown" in a["allergies"] else ""),
                                       ("health history", "unknown" if "unknown" in a["health_history"] else ""))
                  if v == "unknown"]
        if unsure:
            notes.append("You answered \"I don't know\" for: " + ", ".join(unsure) +
                         ". Please check with a doctor or pharmacist before starting any supplement.")
        if any_cautions:
            notes.append("Some products have cautions listed: please read them before buying.")
        return notes

    def _result(self, status: str, meta: dict, **kw) -> dict:
        base = {"status": status, "general": [], "lab_supported": [], "diet_tips": "", "summary": "",
                "questions_to_improve": [], "suggested_questions": [], "notes": [], "recommended_products": [], "disclaimer": DISCLAIMER, "meta": meta}
        base.update(kw)
        return base

    # ------------------------------------------------------------------ main entry
    def assess(self, form: dict) -> dict:
        meta = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "flags": [], "retried": False,
                "used_fallback": False, "catalog_version": self.store.catalog_version(), "shortlisted_product_ids": []}
        try:
            a = parse_assessment(form)
        except AssessmentError as exc:
            return {"status": "invalid", "errors": exc.errors, "message": "Please correct the highlighted answers."}
        a["extra_answers"] = self._clean_extra(form.get("extra_answers"))
        verdict = self.guard.check_input(a["health_goal"] + " " + " ".join(x["answer"] for x in a["extra_answers"]))
        if verdict.action != "allow":
            meta["flags"] = [verdict.rule_id]
            return {"status": "emergency" if verdict.action == "emergency" else "refused", "message": verdict.reply, "meta": meta}

        self._index_products()
        unanswered = self._unanswered(a)
        by_id = {q["id"]: q for q in unanswered}
        coverage = self.store.nutrient_coverage()
        lab_info = labs_mod.evaluate(a["lab_results"], self.labels)

        # ---- Step A
        out = with_feedback(
            lambda feedback: ask(self.model, ASSESS_PROMPT, {
                "max_nutrients": self.s.max_nutrients, "profile": self._profile(a), "menu": self._menu(coverage),
                "unanswered": "\n".join(self._qline(q) for q in unanswered) or "(none)", "correction": feedback}, AssessReply, meta),
            lambda reply: self._validate_assess(reply, a, set(by_id)),
            better=lambda new, old: len(new["nutrients"]) >= len(old["nutrients"]))
        assessed, meta["assess_problems"], meta["retried"] = out.result, out.problems, out.retried
        if out.error:
            meta["error"] = out.error
        if not assessed or (not assessed["nutrients"] and not assessed["missing"] and meta.get("assess_problems")):
            return self._foods_only(a, meta)       # nothing usable came back (not "nothing found"): still give food advice
        self._log_suggestions(assessed["suggested"])
        questions = [{"id": m["question_id"], "text": by_id[m["question_id"]]["text"],
                      "options": by_id[m["question_id"]].get("options", []), "why": m["why"] or by_id[m["question_id"]]["why"]}
                     for m in assessed["missing"]]
        suggested = assessed["suggested"]
        if assessed["concern"]:
            return self._result("consult_doctor", meta, message=CONSULT_DOCTOR, summary=CONSULT_DOCTOR,
                                reason=assessed["reason"] or "Some of your answers need a doctor's attention.")

        # ---- per-nutrient plan
        items, dropped = [], []
        for n in assessed["nutrients"]:
            card = self.cards.get(n["nutrient"])
            if card and evidence_mod.has_matchers(card) and not evidence_mod.matched_risk_factors(card, a):
                dropped.append(n["nutrient"])      # research lists risk factors and none of this customer's answers fits
                continue
            label = self.labels.get(n["nutrient"], n["name"])
            it = self._plan_item(a, n["nutrient"], label, n["confidence"], n["reasoning"], n["based_on"], "general", coverage)
            it["uid"] = n["nutrient"]
            items.append(it)
        meta["dropped_no_risk_factor"] = dropped
        lab_items = []
        for key, info in lab_info.items():
            st = info["status"]
            if st == "low":
                it = self._plan_item(a, self.alias.get(key, key), info["label"], "moderate", info["text"], [], "lab", coverage)
                it["uid"] = f"lab:{key}"
                it["lab"] = info
                lab_items.append(it)
            else:
                note = ("This is within the range on your report, so it is not listed as a need." if st == "normal" else
                        "This is above the range on your report. Please show it to your doctor.")
                lab_items.append({"nutrient": key, "label": info["label"], "source": "lab", "case": "lab_info",
                                  "lab": info, "uid": f"lab:{key}", "reasoning": info["text"] + " " + note, "basis": [],
                                  "confidence": "n/a", "candidate_foods": [], "products": [], "not_suggested": [],
                                  "hold": [], "research": [], "knowledge_basis": "general_knowledge", "research_refs": []})
        if not items and not [i for i in lab_items if i["case"] != "lab_info"]:
            notes = [i["reasoning"] for i in lab_items]
            if not assessed["sufficient"] and questions:
                return self._result("needs_more_information", meta, questions_to_improve=questions,
                                    suggested_questions=suggested, notes=notes,
                                    message="We need a little more information before we can say anything useful.")
            if not assessed["sufficient"]:
                return self._result("consult_doctor", meta, message=CONSULT_DOCTOR, summary=CONSULT_DOCTOR, notes=notes,
                                    suggested_questions=suggested)
            return self._result("no_needs_found", meta, notes=notes, suggested_questions=suggested,
                                summary=("Based on your answers, no particular nutrient stands out. If you have a health "
                                         "concern, please speak to a doctor or dietitian."))
        if self.policy.get("dose_review", "ai") == "ai":     # AI reads the research documents; it can only hold a product back
            dose_review.review(items + lab_items, self.store, self._profile(a), self.model, meta)
        else:
            meta["dose_review"] = "off"
        recommended = bundle.select(items + lab_items, self.s.max_products_total)
        meta["shortlisted_product_ids"] = sorted({x["product"]["id"] for i in items + lab_items for x in i["products"]})

        # ---- Step B
        written = self._write(a, items + lab_items, meta)
        meta["used_fallback"] = written is None
        any_cautions = False
        general, lab_out = [], []
        for it in items:
            r, c = self._render(it, written, None)
            any_cautions = any_cautions or c
            general.append(r)
        for it in lab_items:
            r, c = self._render(it, written, it.get("lab"))
            r["lab"] = {"status": it["lab"]["status"], "text": it["lab"]["text"]}
            any_cautions = any_cautions or c
            lab_out.append(r)
        notes = self._notes(a, any_cautions)
        if not assessed["sufficient"] or questions:
            notes.append("Answering the extra questions below would make this assessment more useful.")
        return self._result("fallback" if written is None else "ok", meta, general=general, lab_supported=lab_out,
                            diet_tips=(written or {}).get("diet_tips", ""),
                            summary=(written or {}).get("summary") or "Here are the results of your assessment.",
                            questions_to_improve=questions, suggested_questions=suggested, notes=notes,
                            recommended_products=[{"id": c["product"]["id"], "name": c["product"]["name"],
                                                   "price_inr": c["product"].get("price_inr"), "covers": c["covers"],
                                                   "cautions": c["cautions"]} for c in recommended])

    def cost_usd(self, result: dict) -> float:
        m = result.get("meta", {})
        return (m.get("input_tokens", 0) * self.s.price_in_per_m + m.get("output_tokens", 0) * self.s.price_out_per_m) / 1e6
