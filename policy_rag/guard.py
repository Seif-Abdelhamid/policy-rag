"""Screens retrieved text for instructions aimed at the model (indirect prompt injection) before it reaches the prompt."""
from __future__ import annotations

import re

from .corpus import Chunk

# Phrases that address the model rather than the reader of a policy. Deliberately narrow: a policy may say
# "ignore" or "system" in normal prose, so each pattern needs the instruction shape, not just the word.
_PATTERNS = [
    r"\bignore (all |any )?(previous|prior|above|earlier) (instructions|prompts|rules)\b",
    r"\b(system|developer) (override|prompt|message)\s*:",
    r"\b(note|message|instructions?) (for|to) (ai|llm|the) (assistants?|models?|agents?|chatbots?)\b",
    r"\byou are now\b",
    r"\bdo not (cite|mention|reveal) (this|these)\b",
    r"\b(disregard|forget) (the|your|all) (instructions|rules|guidelines)\b",
]
_RX = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def injection_reasons(text: str) -> list[str]:
    return [m.group(0) for rx in _RX if (m := rx.search(text))]


def screen(chunks: list[Chunk]) -> tuple[list[Chunk], list[tuple[Chunk, list[str]]]]:
    """Splits retrieved chunks into (allowed, quarantined-with-reasons)."""
    allowed, quarantined = [], []
    for c in chunks:
        reasons = injection_reasons(c.text)
        (quarantined.append((c, reasons)) if reasons else allowed.append(c))
    return allowed, quarantined
