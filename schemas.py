"""Pydantic models for what the AI must return.  LangChain passes these to Gemini as the response schema, so the reply is
structured JSON by construction; code then validates the CONTENT (valid nutrient keys, answered fields, guardrails)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class AssessedNutrient(BaseModel):
    nutrient: str = Field(description='a key from <nutrient_menu>, or "other:<name>" for any other nutrient')
    name: str = Field(description="plain name of the nutrient")
    confidence: str = Field(description='"low" or "moderate" only')
    based_on: list[str] = Field(default_factory=list, description="profile field names the reasoning uses (only answered fields)")
    reasoning: str = Field(description='1-2 sentences framed as "may"; no numbers you were not given')


class MissingInformation(BaseModel):
    question_id: str = Field(description="id from <unanswered_questions>")
    why: str = Field(description="one line: why this answer would help")


class SuggestedQuestion(BaseModel):
    question: str
    why: str


class AssessReply(BaseModel):
    sufficient_information: bool = Field(default=True, description="false if the answers are too thin to judge")
    medical_concern: bool = Field(default=False, description="true if something needs a clinician rather than nutrition advice")
    medical_concern_reason: str = ""
    nutrients: list[AssessedNutrient] = Field(default_factory=list, description="most relevant first; empty if none")
    missing_information: list[MissingInformation] = Field(default_factory=list)
    suggested_new_questions: list[SuggestedQuestion] = Field(default_factory=list, description="at most 3")


class FoodTip(BaseModel):
    id: str = Field(description="a food id from that nutrient's allowed foods")
    tip: str = Field(description="how to include it in everyday Indian meals (max 25 words)")


class ProductReason(BaseModel):
    id: str = Field(description="a product id listed for that nutrient")
    reason: str = Field(description="one line, max 40 words")


class NutrientWrite(BaseModel):
    nutrient: str = Field(description="the nutrient id exactly as given")
    explanation: str = Field(description="max 70 words")
    foods: list[FoodTip] = Field(default_factory=list, description="2-4 foods, only from the allowed list")
    product_reasons: list[ProductReason] = Field(default_factory=list, description="one per listed product id, none if none listed")


class WriteReply(BaseModel):
    nutrients: list[NutrientWrite]
    diet_tips: str = Field(default="", description="general eating advice for this customer, max 60 words")
    summary: str = Field(description="max 70 words")
