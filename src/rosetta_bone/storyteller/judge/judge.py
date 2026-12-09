"""Call Claude to score stories and compare pairs, caching every verdict.

Every verdict is appended to a JSONL cache keyed by (kind, rubric
version, judge model, effort, story content, order, repeat). Re-running
the same command therefore costs nothing and returns the same numbers;
only new stories, a new rubric version, or a new judge model trigger
API calls.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosetta_bone.common.jsonl import append, iter_jsonl
from rosetta_bone.common.logging import get_logger
from rosetta_bone.storyteller.judge.inputs import Story
from rosetta_bone.storyteller.judge.rubric import (
    PAIRWISE_SCHEMA,
    RUBRIC_VERSION,
    SCORE_SCHEMA,
    normalize_score,
    pairwise_system_prompt,
    pairwise_user_prompt,
    score_system_prompt,
    score_user_prompt,
)

_log = get_logger(__name__)

DEFAULT_JUDGE_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"

# Rough list prices per million tokens, for the dry-run estimate only.
_PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}
# Typical tokens per call: rubric + persona + story in, verdict + thinking out.
_EST_IN, _EST_OUT = 3500, 1200


class JudgeError(RuntimeError):
    pass


def estimate_cost(model: str, calls: int) -> float | None:
    price = _PRICES.get(model)
    if price is None:
        return None
    return calls * (_EST_IN * price[0] + _EST_OUT * price[1]) / 1_000_000


def _key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Pair:
    """Sample `sample` of `prompt` from system a and from system b."""
    a: Story
    b: Story


def build_pairs(stories: Iterable[Story], system_a: str, system_b: str) -> list[Pair]:
    """Match stories from two systems by (prompt, sample)."""
    by_key: dict[str, dict[tuple[str, int], Story]] = {system_a: {}, system_b: {}}
    for s in stories:
        if s.system in by_key:
            by_key[s.system][(s.prompt, s.sample)] = s
    a, b = by_key[system_a], by_key[system_b]
    return [Pair(a[k], b[k]) for k in sorted(a) if k in b]


def blind_order(pair: Pair) -> str:
    """Deterministic coin flip: 'ab' shows a first, 'ba' shows b first."""
    h = hashlib.sha1(f"{pair.a.sha}|{pair.b.sha}".encode()).digest()[0]
    return "ab" if h % 2 == 0 else "ba"


class Judge:
    def __init__(
        self,
        client: Any,
        *,
        persona: str,
        cache_path: Path,
        model: str = DEFAULT_JUDGE_MODEL,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = 16000,
    ) -> None:
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.cache_path = cache_path
        self._score_system = score_system_prompt(persona)
        self._pair_system = pairwise_system_prompt(persona)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {
            row["key"]: row for row in iter_jsonl(cache_path) if "key" in row
        }
        self.usage = Usage()

    # ---------- cache keys ----------

    def score_key(self, story: Story, repeat: int = 0) -> str:
        return _key("score", RUBRIC_VERSION, self.model, self.effort, story.sha, repeat)

    def pair_key(self, pair: Pair, order: str) -> str:
        first, second = (pair.a, pair.b) if order == "ab" else (pair.b, pair.a)
        return _key("pair", RUBRIC_VERSION, self.model, self.effort, first.sha, second.sha)

    def cached(self, key: str) -> dict[str, Any] | None:
        return self._cache.get(key)

    # ---------- API ----------

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
        usage = getattr(resp, "usage", None)
        with self._lock:
            self.usage.calls += 1
            if usage is not None:
                self.usage.input_tokens += getattr(usage, "input_tokens", 0) or 0
                self.usage.output_tokens += getattr(usage, "output_tokens", 0) or 0
                self.usage.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            raise JudgeError("judge refused")
        if resp.stop_reason == "max_tokens":
            raise JudgeError("judge hit max_tokens")
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), None)
        if text is None:
            raise JudgeError("judge returned no text block")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise JudgeError(f"judge returned invalid JSON: {exc}") from exc

    def _store(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._cache[row["key"]] = row
            append(self.cache_path, row)

    def _meta(self, key: str, kind: str) -> dict[str, Any]:
        return {
            "key": key,
            "kind": kind,
            "rubric_version": RUBRIC_VERSION,
            "judge_model": self.model,
            "effort": self.effort,
            "judged_at": datetime.now(UTC).isoformat(),
        }

    def score(self, story: Story, repeat: int = 0) -> dict[str, Any]:
        key = self.score_key(story, repeat)
        if (hit := self.cached(key)) is not None:
            return hit
        raw = self._call(
            self._score_system,
            score_user_prompt(prompt=story.prompt, form=story.form, story=story.story),
            SCORE_SCHEMA,
        )
        row = {**self._meta(key, "score"), "story_sha": story.sha, "repeat": repeat,
               "verdict": normalize_score(raw)}
        self._store(row)
        return row

    def compare(self, pair: Pair, order: str) -> dict[str, Any]:
        """Judge one ordering. Returns winner as 'a', 'b' or 'tie'."""
        key = self.pair_key(pair, order)
        if (hit := self.cached(key)) is not None:
            return hit
        first, second = (pair.a, pair.b) if order == "ab" else (pair.b, pair.a)
        raw = self._call(
            self._pair_system,
            pairwise_user_prompt(prompt=pair.a.prompt, form=pair.a.form,
                                 first=first.story, second=second.story),
            PAIRWISE_SCHEMA,
        )
        shown = raw["winner"]
        if shown == "tie":
            winner = "tie"
        else:
            winner_story = first if shown == "1" else second
            winner = "a" if winner_story is pair.a else "b"
        row = {**self._meta(key, "pair"), "first_sha": first.sha, "second_sha": second.sha,
               "shown_winner": shown, "reason": raw.get("reason", ""),
               # Stored relative to content, so the row is valid whichever
               # system labels are used later.
               "winner_sha": None if winner == "tie" else winner_story.sha}
        self._store(row)
        return {**row, "winner": winner}

    # ---------- bulk ----------

    def _run(self, jobs: list[tuple[str, Callable[[], Any]]], workers: int) -> None:
        if not jobs:
            return
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(fn): label for label, fn in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                label = futs[fut]
                try:
                    fut.result()
                except Exception as exc:  # keep going; report at the end
                    msg = f"{label}: {exc}"
                    self.usage.failures.append(msg)
                    _log.warning("judge_call_failed", job=label, error=str(exc))
                if i % 10 == 0 or i == len(futs):
                    _log.info("judge_progress", done=i, total=len(futs))

    def pending_scores(self, stories: list[Story], repeats: int) -> int:
        return sum(1 for s in stories for r in range(repeats)
                   if self.cached(self.score_key(s, r)) is None)

    def score_all(self, stories: list[Story], *, repeats: int = 1, workers: int = 4) -> None:
        jobs = [
            (f"score {s.system} | {s.prompt} #{s.sample} r{r}",
             (lambda s=s, r=r: self.score(s, r)))
            for s in stories for r in range(repeats)
            if self.cached(self.score_key(s, r)) is None
        ]
        self._run(jobs, workers)

    @staticmethod
    def orders_for(pair: Pair, both_orders: bool) -> list[str]:
        return ["ab", "ba"] if both_orders else [blind_order(pair)]

    def pending_pairs(self, pairs: list[Pair], both_orders: bool) -> int:
        return sum(1 for p in pairs for o in self.orders_for(p, both_orders)
                   if self.cached(self.pair_key(p, o)) is None)

    def compare_all(self, pairs: list[Pair], *, both_orders: bool = True, workers: int = 4) -> None:
        jobs = [
            (f"pair {p.a.system} vs {p.b.system} | {p.a.prompt} #{p.a.sample} {o}",
             (lambda p=p, o=o: self.compare(p, o)))
            for p in pairs for o in self.orders_for(p, both_orders)
            if self.cached(self.pair_key(p, o)) is None
        ]
        self._run(jobs, workers)

    def pair_outcome(self, pair: Pair, both_orders: bool) -> str | None:
        """Combine cached orderings into 'a', 'b', 'tie', or None if missing.

        With both orders: a side must win one ordering and at least tie
        the other. A split (each side wins once) is position bias and
        counts as a tie.
        """
        results = []
        for o in self.orders_for(pair, both_orders):
            row = self.cached(self.pair_key(pair, o))
            if row is None:
                return None
            sha = row.get("winner_sha")
            results.append("tie" if sha is None else ("a" if sha == pair.a.sha else "b"))
        a, b = results.count("a"), results.count("b")
        if a > b:
            return "a"
        if b > a:
            return "b"
        return "tie"
