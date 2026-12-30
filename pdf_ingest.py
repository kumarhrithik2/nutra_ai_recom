"""Turn a research-guide PDF into tagged, searchable chunks.   (used by store.ingest_folder for data/catalog/pdfs/*.pdf)

What the 15 company PDFs look like (checked by reading them): they are nutrient research guides, not product sheets.
Three layouts occur, so nothing here assumes one layout:
  A. one chapter per nutrient (ALL-CAPS title, then numbered sections 1-12)      e.g. Trace minerals, Joint & bone
  B. one chapter per topic with a table row per nutrient                         e.g. Vitamin B complex, Cardiovascular
  C. section-first documents with a short block per nutrient                     e.g. Anaemia guide, Choline/antioxidants
Method (no AI; LangChain PyPDFLoader reads the pages, RecursiveCharacterTextSplitter cuts long pieces): extract text per page -> remove page headers and markup -> walk the lines, tracking the
current NUTRIENT (a heading, or the first word of a table row) and the current SECTION (risk factors, safety, ...) ->
cut into chunks of <= ~800 characters, each tagged with nutrient + section + file + page.
"""
from __future__ import annotations

import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_CHARS = 800

SECTIONS = [  # (section label, regex matching the START of a heading line)
    ("Overview", r"introduction|scope"),
    ("Classification", r"classification"),
    ("Functions and food sources", r"biological functions?"),
    ("Risk factors", r"risk factors?|situations where use"),
    ("Deficiency signs", r"signs? and symptoms?|possible symptoms"),
    ("Recommended intake", r"recommended (intake|dietary)|intake, dose|reference intake"),
    ("Upper limit", r"upper intake|upper limit|safety limits?"),
    ("Lab tests", r"relevant (laboratory|assessment)|laboratory tests?"),
    ("Supplement forms", r"supplement forms?|dosage forms?|product forms?"),
    ("Evidence", r"evidence level|evidence (and|interpretation)|evidence summary"),
    ("Safety and interactions", r"safety|precautions|contraindications"),
    ("Relevance", r"relevance to|research interpretation|comparative"),
    ("References", r"scientific references?|references? and useful|research caution|note on use"),
]
SECTION_RES = [(label, re.compile(rf"^(\d+\.\s*)?({pat})\b", re.I)) for label, pat in SECTIONS]

NOISE_LINE = re.compile(r"^.*\bPage\s+\d+\s*$")
MARKUP = re.compile(r"</?(?:b|i|u|br|link|font|para)\b[^>]*>", re.I)


class PdfError(ValueError):
    pass


# ---------------------------------------------------------------------------- extraction
def extract_pages(path: Path) -> list[str]:
    """Text of each page (LangChain's PyPDFLoader)."""
    try:
        from langchain_community.document_loaders import PyPDFLoader
        pages = [d.page_content or "" for d in PyPDFLoader(str(path)).load()]
    except Exception as exc:  # corrupt / encrypted file
        raise PdfError(f"the file could not be read ({exc})") from exc
    if not any(p.strip() for p in pages):
        raise PdfError("no readable text found (a scanned image PDF needs OCR first, or the file is damaged)")
    return pages


def clean_page(text: str) -> list[str]:
    text = MARKUP.sub(" ", text).replace("\u0002", "-").replace("■", "").replace("­", "")
    lines = []
    for i, raw in enumerate(text.splitlines()):
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or (i < 2 and NOISE_LINE.match(line)):
            continue
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------- tagging
class Tagger:
    def __init__(self, aliases: dict[str, list[str]], labels: dict[str, str]):
        self.labels = labels
        self.res = {k: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in sorted(v, key=len, reverse=True))
                                  + r")(?![a-z0-9])", re.I) for k, v in aliases.items()}

    def leading(self, line: str) -> str | None:
        """Nutrient named at the very start of the line (table row / chapter heading), longest match wins."""
        best, best_len = None, 0
        for key, rx in self.res.items():
            m = rx.match(re.sub(r"^\d+\.\s*", "", line))
            if m and len(m.group(0)) > best_len:
                best, best_len = key, len(m.group(0))
        return best

    def mentioned(self, text: str, limit: int = 3) -> list[str]:
        counts = {k: len(rx.findall(text)) for k, rx in self.res.items()}
        return [k for k, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n][:limit]


def _section_of(line: str) -> str | None:
    if len(line) > 90:
        return None
    for label, rx in SECTION_RES:
        if rx.match(line):
            return label
    return None


def _is_nutrient_heading(line: str, tagger: Tagger) -> str | None:
    """'IODINE', '3. IRON', 'FOLATE (VITAMIN B9)', '1. Plant Sterols (β-Sitosterol)' - short line starting with a nutrient."""
    core = re.sub(r"^\d+\.\s*", "", line)
    if len(core) > 70 or core.endswith((".", ",", ";", ":")):
        return None
    if _section_of(line):
        return None
    letters = [c for c in core if c.isalpha()]
    caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.8
    numbered = bool(re.match(r"^\d+\.\s+\S", line)) and len(core.split()) <= 6
    if not (caps or numbered):
        return None
    return tagger.leading(core)


_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=MAX_CHARS, chunk_overlap=0, separators=["\n\n", ". ", "; ", " ", ""])


def _split_long(text: str) -> list[str]:
    return _SPLITTER.split_text(text) if len(text) > MAX_CHARS else [text]


def build_chunks(path: Path, vocab: dict) -> list[dict]:
    """-> [{'heading','text','nutrients','ref'}].  Raises PdfError when the file cannot be read."""
    tagger = Tagger(vocab["nutrient_aliases"], vocab["addresses"])
    pages = extract_pages(Path(path))
    name = Path(path).name
    blocks: list[dict] = []          # {'nutrient','section','page','lines'}
    chapter: str | None = None       # nutrient chapter heading currently open (layout A / C)
    section = "Overview"
    cur: dict | None = None

    def close():
        nonlocal cur
        if cur and cur["lines"]:
            blocks.append(cur)
        cur = None

    def open_block(nutrient, page):
        nonlocal cur
        close()
        cur = {"nutrient": nutrient, "section": section, "page": page, "lines": []}

    for page_no, page in enumerate(pages, 1):
        for line in clean_page(page):
            heading_nutrient = _is_nutrient_heading(line, tagger)
            if heading_nutrient and len(line) < 70:
                chapter, section = heading_nutrient, "Overview"
                close()
                continue
            sec = _section_of(line)
            if sec:
                section = sec
                close()
                continue
            if re.match(r"^(Nutritional, Clinical and Nutraceutical Research Guide|Topics covered|Ingredients covered)", line):
                continue
            if chapter is None:                       # layout B/C: the row's first word names the nutrient
                lead = tagger.leading(line)
                if lead and (cur is None or cur["nutrient"] != lead or len(" ".join(cur["lines"])) > MAX_CHARS):
                    open_block(lead, page_no)
            if cur is None:
                open_block(chapter, page_no)
            cur["lines"].append(line)
            if len(" ".join(cur["lines"])) > MAX_CHARS * 1.2:
                open_block(cur["nutrient"], page_no)
    close()

    chunks = []
    for b in blocks:
        text = " ".join(b["lines"]).strip()
        if len(text) < 40:
            continue
        nutrients = [b["nutrient"]] if b["nutrient"] else tagger.mentioned(text)
        label = vocab["addresses"].get(b["nutrient"]) if b["nutrient"] else None
        label = label or (vocab["addresses"][nutrients[0]] if nutrients else "General")
        for piece in _split_long(text):
            chunks.append({"heading": f"{label} > {b['section']}", "text": piece, "nutrients": nutrients,
                           "ref": f"{name}, p.{b['page']}"})
    if not chunks:
        raise PdfError("text was found but no usable sections could be built from it")
    return chunks
