"""Krillion game simulator: answer matching and the per-prompt episode."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from rapidfuzz import fuzz, process

from krillion.text import clean_output, normalize, variants

TIER_POINTS: dict[str, int] = {
    "krillion": 100,
    "deepcut": 85,
    "rare": 60,
    "schooler": 30,
    "tooclever": 15,
    "plankton": 10,
}
TIER_NAMES: dict[str, str] = {
    "krillion": "One in a Krillion",
    "deepcut": "Deep Cut",
    "rare": "Rare",
    "schooler": "Schooler",
    "tooclever": "Too Clever",
    "plankton": "Plankton",
}
K = 5
FUZZY_CUTOFF = 95
FUZZY_MIN_CHARS = 6


@dataclass(frozen=True)
class Match:
    kind: Literal["accept", "correction", "miss"]
    answer: str | None
    tier: str | None
    points: int
    how: Literal["exact", "variant", "fuzzy", "none"]


_MISS = Match("miss", None, None, 0, "none")


class AnswerSet:
    """Normalized answer index for one prompt."""

    def __init__(self, index: dict[str, tuple[str, str, int]]):
        self._index = index
        self._fuzzy_keys = [k for k in index if len(k) >= FUZZY_MIN_CHARS]
        by_points = sorted(index, key=lambda k: index[k][2])
        self._unspaced = {k.replace(" ", ""): k for k in by_points}

    @classmethod
    def from_rows(cls, rows: Iterable[tuple[str, str]]) -> "AnswerSet":
        index: dict[str, tuple[str, str, int]] = {}
        for answer, tier in rows:
            key = normalize(answer)
            points = TIER_POINTS[tier]
            if key and (key not in index or points > index[key][2]):
                index[key] = (answer, tier, points)
        return cls(index)

    def _accept(self, key: str, how: Literal["exact", "variant", "fuzzy"]) -> Match:
        answer, tier, points = self._index[key]
        return Match("accept", answer, tier, points, how)

    def match(self, text: str) -> Match:
        norm = normalize(text)
        if not norm:
            return _MISS
        if norm in self._index:
            return self._accept(norm, "exact")
        hits = [v for v in variants(norm) if v in self._index]
        if hits:
            return self._accept(max(hits, key=lambda v: self._index[v][2]), "variant")
        unspaced = norm.replace(" ", "")
        if unspaced in self._unspaced:
            return self._accept(self._unspaced[unspaced], "fuzzy")
        if len(norm) >= FUZZY_MIN_CHARS and self._fuzzy_keys:
            found = process.extractOne(
                norm, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF
            )
            if found is not None:
                answer, tier, _ = self._index[found[0]]
                return Match("correction", answer, tier, 0, "fuzzy")
        return _MISS


@dataclass(frozen=True)
class Try:
    raw: str
    cleaned: str
    kind: str
    feedback: str
    matched: str | None
    how: str


class Episode:
    """One prompt: up to `k` submissions, ending at the first accepted answer."""

    def __init__(self, prompt_text: str, answers: AnswerSet, k: int = K):
        self.prompt_text = prompt_text
        self.answers = answers
        self.k = k
        self.tries: list[Try] = []
        self.locked: Match | None = None
        self._pending: tuple[str, Match] | None = None  # (normalized original, correction)

    @property
    def tries_left(self) -> int:
        return self.k - len(self.tries)

    @property
    def done(self) -> bool:
        return self.locked is not None or self.tries_left <= 0

    @property
    def points(self) -> int:
        return self.locked.points if self.locked else 0

    def submit(self, raw: str) -> str:
        if self.done:
            raise ValueError("episode is already done")
        cleaned = clean_output(raw)
        norm = normalize(cleaned)
        pending, self._pending = self._pending, None
        result = self.answers.match(cleaned)
        if pending is not None:
            original, correction = pending
            if norm == original or norm == normalize(correction.answer or ""):
                result = Match(
                    "accept",
                    correction.answer,
                    correction.tier,
                    TIER_POINTS[correction.tier or ""],
                    "fuzzy",
                )
        n = len(self.tries) + 1
        if result.kind == "accept":
            self.locked = result
            name = TIER_NAMES[result.tier or ""]
            feedback = f'Try {n}: "{cleaned}" - accepted: {name} ({result.points} points).'
        elif result.kind == "correction":
            self._pending = (norm, result)
            feedback = (
                f'Try {n}: "{cleaned}" - did you mean "{result.answer}"? '
                "Submit it again to confirm, or try something else."
            )
        else:
            feedback = f'Try {n}: "{cleaned}" - no echo.'
        self.tries.append(Try(raw, cleaned, result.kind, feedback, result.answer, result.how))
        return feedback
