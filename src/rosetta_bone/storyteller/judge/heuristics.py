"""Deterministic checks that need no model call.

These run on every story for free and give the same answer every time,
so they anchor the LLM verdicts: if the judge says "no glitches" and
the script check finds Hangul, the report shows both.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

# Letters from scripts a dog narrating in English never needs. Latin
# (with accents), digits, punctuation and emoji are allowed.
_ALLOWED_SCRIPTS = ("LATIN",)

# camelCase / PascalCase with an inner capital (OptionsResolver,
# getValue), or snake_case identifiers. Plain words in ALL CAPS
# ("BACON") do not match.
_CODEISH = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z]*|[A-Z][a-z]{2,}[A-Z][A-Za-z]*|[a-z]+_[a-z_]+)\b")

# Chat-template and markup tokens that leak from base models.
_TEMPLATE = re.compile(r"<\|[^|>]{1,40}\|>|\[/?INST\]|</?s>|<\|?eot_id\|?>|assistant\n")

_WORD = re.compile(r"[A-Za-z']+")


def _foreign_runs(text: str) -> list[str]:
    runs: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if not name.startswith(_ALLOWED_SCRIPTS):
                cur.append(ch)
                continue
        if cur:
            runs.append("".join(cur))
            cur = []
    if cur:
        runs.append("".join(cur))
    return runs


def glitch_tokens(text: str) -> list[str]:
    """Stretches of text that look like model glitches, in order found."""
    found = _foreign_runs(text)
    found += _CODEISH.findall(text)
    found += _TEMPLATE.findall(text)
    seen: set[str] = set()
    out = []
    for g in found:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    """Share of word n-grams that are repeats of an earlier n-gram.

    0.0 means every 4-word window is unique. Comic repetition in this
    voice ("Bacon. Bacon. BACON.") lands around 0.05 to 0.15; a story
    stuck in a loop is usually above 0.3.
    """
    words = [w.lower() for w in _WORD.findall(text)]
    if len(words) < n + 1:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    repeats = sum(c - 1 for c in counts.values())
    return round(repeats / len(grams), 4)


def max_line_repeat(text: str) -> int:
    """How many times the most common non-trivial sentence appears."""
    sentences = [s.strip().lower() for s in re.split(r"[.!?\n]+", text)]
    sentences = [s for s in sentences if len(s.split()) >= 3]
    if not sentences:
        return 0
    return Counter(sentences).most_common(1)[0][1]


def violation_hits(text: str, violations: tuple[str, ...]) -> list[str]:
    low = text.lower()
    return [v for v in violations if v.lower() in low]


@dataclass(frozen=True)
class Heuristics:
    words: int
    glitch_tokens: list[str]
    repeated_4gram_ratio: float
    max_sentence_repeat: int
    persona_violations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze(text: str, violations: tuple[str, ...] = ()) -> Heuristics:
    return Heuristics(
        words=len(_WORD.findall(text)),
        glitch_tokens=glitch_tokens(text),
        repeated_4gram_ratio=repeated_ngram_ratio(text),
        max_sentence_repeat=max_line_repeat(text),
        persona_violations=violation_hits(text, violations),
    )
