"""All settings in one place: environment variables or a .env file (read by pydantic-settings; names are the upper-case field names
unless an alias is shown)."""
from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data"


def _alias(name: str) -> AliasChoices:
    return AliasChoices(name, name.lower())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(BASE_DIR / ".env", ".env"), extra="ignore", frozen=True, populate_by_name=True,
                                      env_ignore_empty=True)
    # --- AI model (LangChain) ---
    provider: str = Field("fake", validation_alias=_alias("LLM_PROVIDER"))          # fake (offline) | gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    temperature: float | None = Field(None, validation_alias=_alias("LLM_TEMPERATURE"))
    max_output_tokens: int = 4096
    timeout_seconds: float = Field(60, validation_alias=_alias("LLM_TIMEOUT_SECONDS"))
    llm_max_retries: int = 2                  # network / quota retries done by the LangChain client
    # --- embeddings (off by default: keyword search only) ---
    embed_provider: str = "none"              # none | gemini | hash (offline test)
    embed_model: str = "gemini-embedding-2"
    embed_dims: int = 768
    embed_batch_size: int = 40                # chunks per embedding request group during ingest
    embed_batch_tokens: int = 20000           # rough token cap per group (free tier: 30K tokens/minute)
    embed_pause_seconds: int = 120            # wait between groups (free tier: 100 requests/minute)
    embed_daily_budget: int = 800             # embeddings per day that ingest may use (free tier: 1000/day)
    min_similarity: float = 0.55              # minimum cosine similarity for a goal match (real embeddings only)
    # --- files ---
    db_path: Path = DATA / "catalog.db"
    catalog_dir: Path = DATA / "catalog"
    vocab_path: Path = DATA / "vocabulary.json"
    safety_policy_path: Path = DATA / "safety_policy.json"
    guard_rules_path: Path = DATA / "assess_guard_rules.json"
    nutrient_safety_path: Path = DATA / "nutrient_safety.json"
    foods_path: Path = DATA / "foods.json"
    questions_path: Path = DATA / "questions.json"
    suggestions_path: Path = DATA / "suggested_questions.jsonl"
    evidence_path: Path = DATA / "evidence_cards.json"
    reference_intakes_path: Path | None = DATA / "reference_intakes.json"
    products_table_path: Path = Field(DATA / "products.csv", validation_alias=_alias("PRODUCTS_TABLE"))
    product_safety_path: Path = Field(DATA / "product_safety.csv", validation_alias=_alias("PRODUCT_SAFETY"))
    # --- behaviour ---
    questionnaire_rounds: int = 2
    max_nutrients: int = 6                    # nutrients the AI may name per customer
    max_foods_per_nutrient: int = 5
    max_products_per_need: int = 2            # products shown per need when bundling is off
    max_products_total: int = 3               # fewest-products bundling: at most this many products overall (0 = bundling off)
    goal_candidates: int = 8                  # products pulled by the health-goal search before safety screening
    max_goal_products: int = 3
    goal_support: bool = False                # also suggest products for the free-text health goal
    research_per_item: int = 2                # research snippets fetched per finding
    max_context_chars: int = 6000             # hard cap on product + research text sent to the model
    price_in_per_m: float = Field(0.10, validation_alias=_alias("PRICE_INPUT_PER_M"))
    price_out_per_m: float = Field(0.40, validation_alias=_alias("PRICE_OUTPUT_PER_M"))

    @field_validator("provider", "embed_provider", mode="before")
    @classmethod
    def _lower(cls, v):
        return str(v).strip().lower()


def get_settings() -> Settings:
    return Settings()
