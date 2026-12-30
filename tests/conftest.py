import dataclasses
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from config import get_settings
from embeddings import HashEmbedder
from fake_llm import FakeChatModel
from recommender import Recommender
from store import CatalogStore

FIX = Path(__file__).resolve().parent / "fixtures"   # frozen test data: your real data/ folder can change freely
CFG = FIX / "config"
SETTINGS = get_settings().model_copy(update=dict(
    provider="fake", goal_support=False, max_nutrients=6, max_foods_per_nutrient=5,
    catalog_dir=FIX / "catalog", vocab_path=CFG / "vocabulary.json", foods_path=CFG / "foods.json",
    questions_path=CFG / "questions.json", evidence_path=CFG / "evidence_cards.json", suggestions_path=Path(tempfile.mkdtemp()) / "suggested.jsonl",
    safety_policy_path=CFG / "safety_policy.json", nutrient_safety_path=CFG / "nutrient_safety.json",
    guard_rules_path=CFG / "assess_guard_rules.json", reference_intakes_path=None, max_products_total=0))
VOCAB = json.loads(SETTINGS.vocab_path.read_text(encoding="utf-8"))


SpyProvider = FakeChatModel          # the offline chat model remembers every prompt it was sent in `.sent`


def sample(name, **changes):
    data = json.loads((FIX / "samples" / f"{name}.json").read_text(encoding="utf-8"))
    data.update(changes)
    return data


@pytest.fixture
def form():
    return sample("vegan_desk")


@pytest.fixture
def catalog_copy(tmp_path):
    dest = tmp_path / "catalog"
    shutil.copytree(SETTINGS.catalog_dir, dest)
    return dest


def make_store():
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    store.ingest_folder(SETTINGS.catalog_dir)
    return store


def make_bot(settings=SETTINGS, model=None):
    model = model or FakeChatModel()
    return Recommender(settings, model, make_store()), model
