"""Embeddings (turn text into vectors for meaning-based search) through LangChain.

EMBED_PROVIDER: none (default: keyword search only, nothing is sent anywhere) | gemini | hash (offline stand-in for tests).
To switch meaning-based search on later: set EMBED_PROVIDER=gemini and run ingest.py. No other code changes.
`Embedder` is a thin wrapper that gives the store one interface (name, dims, embed(texts, kind)) and normalises vectors,
so a dot product equals cosine similarity."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from config import Settings
from llm import LLMError, _status
from textutil import words


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashEmbeddings(Embeddings):
    """Offline stand-in: captures shared words only (good enough to test the flow without a key; NOT semantic)."""
    dims = 256

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for w in words(text):
            w = w[:-1] if w.endswith("s") and len(w) > 3 else w
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            vec[h % self.dims] += 1.0 if (h >> 20) & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


@dataclass
class Embedder:
    model: Embeddings | None
    name: str
    dims: int
    semantic: bool

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        if self.model is None:
            raise LLMError("embeddings are switched off (EMBED_PROVIDER=none)")
        try:
            vecs = self.model.embed_documents(texts) if kind == "document" else [self.model.embed_query(t) for t in texts]
        except Exception as exc:  # noqa: BLE001 - quota / network errors become one error type (429 keeps its status)
            raise LLMError(f"embedding call failed: {exc}", _status(exc)) from exc
        return [_normalise(v) for v in vecs]


def make_embedder(s: Settings) -> Embedder:
    if s.embed_provider == "gemini":
        if not s.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        model = GoogleGenerativeAIEmbeddings(model=f"models/{s.embed_model}", google_api_key=s.gemini_api_key,
                                             output_dimensionality=s.embed_dims)
        return Embedder(model, f"{s.embed_model}:{s.embed_dims}", s.embed_dims, True)
    return HashEmbedder() if s.embed_provider == "hash" else NullEmbedder()


class NullEmbedder(Embedder):
    """Embeddings switched off (the default)."""
    def __init__(self):
        super().__init__(None, "none", 0, False)


class HashEmbedder(Embedder):
    """Offline word-overlap embeddings for tests and demos."""
    def __init__(self):
        super().__init__(HashEmbeddings(), "hash-256", HashEmbeddings.dims, False)
