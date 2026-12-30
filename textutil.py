"""Small text helpers shared by the catalogue store (chunking and full-text query building)."""
from __future__ import annotations

import re

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

STOPWORDS = set(
    "a an the and or but if of to in on at for with by from as is are was were be been being it its "
    "this that these those i me my we our you your do does did can could should would will may might "
    "have has had not no so than then there what which who whom how when where why about into over "
    "also just any some more most very want need like get "
    "support supports daily general keep help helps improve better up all time feel".split()
)
CHUNK_CHARS = 800


_MARKDOWN = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=True)
_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=0)


def chunk_text(text: str, max_chars: int = CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split markdown into (heading, chunk) pairs: '#' headings define sections, long sections are cut to about max_chars."""
    splitter = _SPLITTER if max_chars == CHUNK_CHARS else RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0)
    out = []
    for doc in _MARKDOWN.split_text(text):
        heading = next((doc.metadata[k] for k in ("h3", "h2", "h1") if k in doc.metadata), "General")
        out += [(heading, piece) for piece in splitter.split_text(doc.page_content)]
    return out


def words(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


def build_fts_query(question: str) -> str:
    terms = list(dict.fromkeys(words(question)))
    return " OR ".join(f'"{t}"' for t in terms)
