"""Frozen section alignment and response classification for report protocol v7."""
import re
import unicodedata

SECTIONS = ("history", "examination", "results", "assessment_and_plan")
ALIASES = {
    "history": ("history", "subjective", "chief complaint", "cc", "hpi", "history of present illness",
                "review of systems", "ros", "social history", "medical history", "past medical history",
                "family history", "past history", "medications", "current medications", "allergies",
                "surgical history", "past surgical history", "birth history"),
    "examination": ("examination", "objective exam", "physical examination", "physical exam", "exam",
                    "vitals", "vital signs", "vitals reviewed"),
    "results": ("results", "objective results", "laboratory results", "lab results", "investigations"),
    "assessment_and_plan": ("assessment and plan", "assessment & plan", "assessment/plan", "a/p",
                            "assessment", "plan", "impression", "instructions", "procedure"),
}
LOOKUP = {alias: section for section, aliases in ALIASES.items() for alias in aliases}
SPECIAL = re.compile(r"<\|[^>\n]+\|>|</?s>|\[/?INST\]", re.I)
PLACEHOLDER = re.compile(r"\bnot mentioned in the transcript\b[.!]?", re.I)
REFUSAL = re.compile(
    r"\b(?:i (?:cannot|can't|can not|am unable to)|i'm unable to|"
    r"as an ai|unable to (?:generate|provide|write)|"
    r"(?:cannot|can't) (?:generate|provide|write))\b", re.I)


def clean(text):
    return SPECIAL.sub("", unicodedata.normalize("NFC", text)).replace("\r\n", "\n").replace("\r", "\n")


def normalize_content(text):
    return " ".join(PLACEHOLDER.sub("", clean(text)).lower().split())


def split_sections(text, include_preamble=True):
    """Map documented ACI headings; unheaded text goes to History, never disappears.

    Unknown subheadings remain content. Missing sections are empty. Repeated aliases
    append to the same canonical section. Only heading lines / colon prefixes match.
    """
    parts = {name: [] for name in SECTIONS}
    current, recognized = ("history" if include_preamble else None), set()
    for line in clean(text).splitlines():
        candidate = re.sub(r"^\s*(?:#{1,6}\s*|\d+[.)]\s*)", "", line).strip()
        candidate = candidate.replace("**", "").strip()
        prefix, sep, rest = candidate.partition(":")
        key = prefix.strip().lower().replace("_", " ")
        if key in LOOKUP:
            current = LOOKUP[key]
            recognized.add(current)
            if sep and rest.strip():
                parts[current].append(rest)
        elif current is not None:
            parts[current].append(line)
    return {name: normalize_content("\n".join(lines)) for name, lines in parts.items()}, recognized


def response_kind(text):
    """Conservative, reproducible heuristic, not a clinical refusal detector.

    Empty means no alphanumeric content after removal of model special tokens.
    Full refusal: <=120 words, refusal phrase, and no substantive headed section.
    A note with a refusal disclaimer plus clinical sections remains scoreable.
    """
    text = clean(text)
    if not re.search(r"[a-zA-Z0-9]", text):
        return "empty"
    sections, headings = split_sections(text, include_preamble=False)
    substantive = any(sections[s] and not REFUSAL.search(sections[s]) for s in headings)
    if len(text.split()) <= 120 and REFUSAL.search(text) and not substantive:
        return "refusal"
    return "note"
