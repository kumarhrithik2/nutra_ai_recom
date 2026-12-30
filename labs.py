"""Optional lab-report evidence, kept completely separate from the general questionnaire.

The customer types the value AND the reference range printed on their own report, so this app needs no
cut-offs of its own. Python compares the two; the AI never interprets numbers.
A result never confirms a deficiency (only a doctor does).
"""
from __future__ import annotations


def status(entry: dict) -> str:
    v, lo, hi = entry["value"], entry.get("ref_low"), entry.get("ref_high")
    if lo is not None and v < lo:
        return "low"
    if hi is not None and v > hi:
        return "high"
    return "normal"


def describe(label: str, entry: dict) -> str:
    unit = f" {entry['unit']}" if entry.get("unit") else ""
    rng = " to ".join(f"{x:g}" for x in (entry.get("ref_low"), entry.get("ref_high")) if x is not None)
    s = status(entry)
    word = {"low": "below", "high": "above", "normal": "within"}[s]
    return f"Your report shows {label} of {entry['value']:g}{unit}, which is {word} the reference range on your report ({rng}{unit})."


def evaluate(lab_results: dict, labels: dict) -> dict:
    """-> {nutrient_key: {'status','text'}} for every lab test given (keys the app does not know are kept too)."""
    out = {}
    for key, entry in lab_results.items():
        label = labels.get(key) or key.replace("_", " ").capitalize()
        out[key] = {"status": status(entry), "text": describe(label, entry), "label": label}
    return out
