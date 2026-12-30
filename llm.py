"""AI access through LangChain.

  make_model(settings)                       -> a LangChain chat model (Gemini, or the offline fake for tests / demos)
  ask(model, prompt, variables, Schema, meta) -> a validated Pydantic object, or None if the reply did not fit the schema
  with_feedback(call, check)                  -> the one "ask, validate the CONTENT, tell the model what was wrong, ask once more" loop

LangChain does the HTTP, retries on quota / network errors, structured (schema-enforced) output and token accounting;
this file only adds our error type and the feedback loop."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from config import Settings


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status            # 429 = quota / rate limit when the API said so


def make_model(s: Settings):
    if s.provider == "gemini":
        if not s.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        from langchain_google_genai import ChatGoogleGenerativeAI
        extra = {"temperature": s.temperature} if s.temperature is not None else {}
        return ChatGoogleGenerativeAI(model=s.gemini_model, google_api_key=s.gemini_api_key, max_output_tokens=s.max_output_tokens,
                                      timeout=s.timeout_seconds, max_retries=s.llm_max_retries, **extra)
    if s.provider == "fake":
        from fake_llm import FakeChatModel
        return FakeChatModel()
    raise LLMError(f"Unknown LLM_PROVIDER '{s.provider}' (use fake or gemini)")


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    return 429 if ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)) else None


def ask(model, prompt, variables: dict, schema, meta: dict):
    """One structured call. Counts calls and tokens in `meta`. Returns the parsed `schema` object, or None when the model's reply
    could not be parsed into it. Raises LLMError when the call itself failed."""
    chain = prompt | model.with_structured_output(schema, include_raw=True)
    try:
        out = chain.invoke(variables)
    except Exception as exc:  # noqa: BLE001 - every API / network failure becomes one error type
        raise LLMError(f"model call failed: {exc}", _status(exc)) from exc
    usage = getattr(out["raw"], "usage_metadata", None) or {}
    meta["llm_calls"] = meta.get("llm_calls", 0) + 1
    meta["input_tokens"] = meta.get("input_tokens", 0) + usage.get("input_tokens", 0)
    meta["output_tokens"] = meta.get("output_tokens", 0) + usage.get("output_tokens", 0)
    return out["parsed"]


def feedback_text(problems: list[str]) -> str:
    """The text added to the next request so the model knows exactly what to fix."""
    return ("\n\n<rewrite_instructions>\nYour previous reply had problems. Fix them and answer again in full:\n" +
            "\n".join(f"- {p}" for p in problems) + "\n</rewrite_instructions>")


@dataclass
class Outcome:
    result: object = None
    problems: list[str] = field(default_factory=list)
    retried: bool = False
    error: str = ""


def with_feedback(call: Callable[[str], object], check: Callable[[object], tuple[object, list[str]]], *, attempts: int = 2,
                  better: Callable[[object, object], bool] | None = None) -> Outcome:
    """call(feedback_text) -> parsed reply or None.   check(parsed) -> (result or None, problems).
    Stops at the first result without problems. Otherwise asks again with the problems listed; the best result so far is kept
    (`better(new, old)` decides, default: the first one). An API failure after a first usable result keeps that result."""
    out, feedback = Outcome(), ""
    for attempt in range(attempts):
        try:
            parsed = call(feedback)
        except LLMError as exc:
            out.error = str(exc)
            break
        result, problems = check(parsed) if parsed is not None else (None, ["Your reply did not fit the required format."])
        out.problems = problems
        if result is not None and (out.result is None or (better and better(result, out.result))):
            out.result = result
        if result is not None and not problems:
            break
        feedback = feedback_text(problems)
        if attempt + 1 < attempts:
            out.retried = True
    return out
