"""Call Claude to score stories and compare pairs, caching every verdict.

Every verdict is appended to a JSONL cache keyed by (kind, rubric
version, judge model, effort, story content, order, repeat). Re-running
the same command therefore costs nothing and returns the same numbers;
only new stories, a new rubric version, or a new judge model trigger
API calls.

Calls go either one by one (`batch=False`, results in seconds) or as one
Message Batch (`batch=True`, half price, usually minutes). Both send the
exact same request body, so their verdicts share cache keys and are
interchangeable. Every submitted batch is recorded in a manifest next to
the cache before the run waits on it, so an interrupted run picks the
batch up again instead of paying for it twice.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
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
from rosetta_bone.storyteller.sft.cost import PRICE_TABLE, estimate_cost_usd
from rosetta_bone.storyteller.sft.cost import Usage as TokenUsage

_log = get_logger(__name__)

DEFAULT_JUDGE_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"

# Typical tokens per call, for the dry-run estimate only: the rubric and
# persona (a cached system prompt), the story, and verdict + thinking out.
# Measured on 15 Opus 5.5 score calls at effort medium (2026-12-09):
# ~4,430 cached system tokens, ~580 story tokens, 320-440 output tokens.
_EST_SYSTEM, _EST_STORY, _EST_OUT = 4400, 600, 450
# Message Batches accept up to 100,000 requests; stay well under it.
_BATCH_CHUNK = 5000


class JudgeError(RuntimeError):
    pass


def estimate_cost(model: str, calls: int, *, batch: bool = False) -> float | None:
    """Rough dollars for `calls` judge calls, system prompt read from cache."""
    if model not in PRICE_TABLE:
        return None
    per_call = TokenUsage(input_tokens=_EST_STORY, output_tokens=_EST_OUT,
                          cache_read_input_tokens=_EST_SYSTEM,
                          cache_creation_input_tokens=0)
    return calls * estimate_cost_usd(per_call, model=model, batch=batch)


def _key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    batches: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Job:
    """One judge call: what to send, and what to record when it returns."""
    key: str
    label: str
    system: str
    user: str
    schema: dict[str, Any]
    ctx: dict[str, Any]


def _usage_dict(usage: Any) -> dict[str, int]:
    def get(name: str) -> int:
        return (getattr(usage, name, 0) or 0) if usage is not None else 0
    return {
        "input_tokens": get("input_tokens"),
        "output_tokens": get("output_tokens"),
        "cache_read_input_tokens": get("cache_read_input_tokens"),
        "cache_creation_input_tokens": get("cache_creation_input_tokens"),
    }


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
        batch_manifest: Path | None = None,
        poll_interval: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.cache_path = cache_path
        self.batch_manifest = batch_manifest or cache_path.parent / "batches.jsonl"
        self.poll_interval = poll_interval
        self._sleep = sleep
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

    # ---------- requests ----------

    def _ctx(self, key: str, kind: str, **extra: Any) -> dict[str, Any]:
        return {"key": key, "kind": kind, "rubric_version": RUBRIC_VERSION,
                "judge_model": self.model, "effort": self.effort, **extra}

    def score_job(self, story: Story, repeat: int = 0) -> Job:
        key = self.score_key(story, repeat)
        return Job(
            key=key,
            label=f"score {story.system} | {story.prompt} #{story.sample} r{repeat}",
            system=self._score_system,
            user=score_user_prompt(prompt=story.prompt, form=story.form, story=story.story),
            schema=SCORE_SCHEMA,
            ctx=self._ctx(key, "score", story_sha=story.sha, repeat=repeat),
        )

    def pair_job(self, pair: Pair, order: str) -> Job:
        key = self.pair_key(pair, order)
        first, second = (pair.a, pair.b) if order == "ab" else (pair.b, pair.a)
        return Job(
            key=key,
            label=f"pair {pair.a.system} vs {pair.b.system} | {pair.a.prompt} "
                  f"#{pair.a.sample} {order}",
            system=self._pair_system,
            user=pairwise_user_prompt(prompt=pair.a.prompt, form=pair.a.form,
                                      first=first.story, second=second.story),
            schema=PAIRWISE_SCHEMA,
            ctx=self._ctx(key, "pair", first_sha=first.sha, second_sha=second.sha),
        )

    def params(self, job: Job, *, cache_ttl: str | None = None) -> dict[str, Any]:
        """The Messages request body. Identical for direct and batch calls,
        except that batches keep the cached system prompt for an hour."""
        cache_control: dict[str, str] = {"type": "ephemeral"}
        if cache_ttl:
            cache_control["ttl"] = cache_ttl
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": job.system, "cache_control": cache_control}],
            "messages": [{"role": "user", "content": job.user}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": job.schema},
            },
        }

    @staticmethod
    def _parse(msg: Any) -> dict[str, Any]:
        if msg.stop_reason == "refusal":
            raise JudgeError("judge refused")
        if msg.stop_reason == "max_tokens":
            raise JudgeError("judge hit max_tokens")
        text = next((b.text for b in msg.content if getattr(b, "type", "") == "text"), None)
        if text is None:
            raise JudgeError("judge returned no text block")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise JudgeError(f"judge returned invalid JSON: {exc}") from exc

    def _account(self, model: str, usage: dict[str, int], batch: bool) -> None:
        with self._lock:
            self.usage.calls += 1
            self.usage.input_tokens += usage["input_tokens"]
            self.usage.output_tokens += usage["output_tokens"]
            self.usage.cache_read_tokens += usage["cache_read_input_tokens"]
            self.usage.cache_write_tokens += usage["cache_creation_input_tokens"]
            if model in PRICE_TABLE:
                self.usage.cost_usd += estimate_cost_usd(
                    TokenUsage(**usage), model=model, batch=batch)

    def _record(self, ctx: dict[str, Any], raw: dict[str, Any],
                usage: dict[str, int], batch: bool) -> dict[str, Any]:
        """Turn a parsed verdict into a cache row and store it."""
        meta = {
            "key": ctx["key"], "kind": ctx["kind"], "rubric_version": ctx["rubric_version"],
            "judge_model": ctx["judge_model"], "effort": ctx["effort"],
            "judged_at": datetime.now(UTC).isoformat(),
        }
        if ctx["kind"] == "score":
            row = {**meta, "story_sha": ctx["story_sha"], "repeat": ctx["repeat"],
                   "verdict": normalize_score(raw)}
        else:
            shown = raw["winner"]
            winner_sha = None if shown == "tie" else (
                ctx["first_sha"] if shown == "1" else ctx["second_sha"])
            # Stored relative to content, so the row is valid whichever
            # system labels are used later.
            row = {**meta, "first_sha": ctx["first_sha"], "second_sha": ctx["second_sha"],
                   "shown_winner": shown, "reason": raw.get("reason", ""),
                   "winner_sha": winner_sha}
        row["usage"] = usage
        row["batch"] = batch
        self._store(row)
        return row

    def _call(self, job: Job) -> dict[str, Any]:
        resp = self.client.messages.create(**self.params(job))
        usage = _usage_dict(getattr(resp, "usage", None))
        self._account(self.model, usage, batch=False)
        return self._record(job.ctx, self._parse(resp), usage, batch=False)

    def _store(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._cache[row["key"]] = row
            append(self.cache_path, row)

    def score(self, story: Story, repeat: int = 0) -> dict[str, Any]:
        key = self.score_key(story, repeat)
        if (hit := self.cached(key)) is not None:
            return hit
        return self._call(self.score_job(story, repeat))

    def compare(self, pair: Pair, order: str) -> dict[str, Any]:
        """Judge one ordering. Returns winner as 'a', 'b' or 'tie'."""
        key = self.pair_key(pair, order)
        row = self.cached(key) or self._call(self.pair_job(pair, order))
        sha = row.get("winner_sha")
        winner = "tie" if sha is None else ("a" if sha == pair.a.sha else "b")
        return {**row, "winner": winner}

    # ---------- batches ----------

    def _open_batches(self) -> dict[str, dict[str, Any]]:
        """Submitted batches whose results have not been collected yet."""
        open_: dict[str, dict[str, Any]] = {}
        for row in iter_jsonl(self.batch_manifest):
            bid = row.get("batch_id")
            if not bid:
                continue
            if row.get("status") == "submitted":
                open_[bid] = row
            elif row.get("status") == "collected":
                open_.pop(bid, None)
        return open_

    def _wait(self, batch_id: str) -> None:
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                return
            counts = getattr(b, "request_counts", None)
            _log.info("judge_batch_waiting", batch_id=batch_id, status=b.processing_status,
                      processing=getattr(counts, "processing", None),
                      succeeded=getattr(counts, "succeeded", None))
            self._sleep(self.poll_interval)

    def _collect(self, manifest_row: dict[str, Any]) -> None:
        bid = manifest_row["batch_id"]
        ctxs: dict[str, dict[str, Any]] = manifest_row["requests"]
        self._wait(bid)
        n_ok = 0
        for r in self.client.messages.batches.results(bid):
            ctx = ctxs.get(r.custom_id)
            if ctx is None:
                continue
            label = f"{ctx['kind']} {ctx['key'][:10]} (batch {bid})"
            if r.result.type != "succeeded":
                self.usage.failures.append(f"{label}: {r.result.type}")
                continue
            msg = r.result.message
            usage = _usage_dict(getattr(msg, "usage", None))
            self._account(ctx["judge_model"], usage, batch=True)
            try:
                self._record(ctx, self._parse(msg), usage, batch=True)
                n_ok += 1
            except (JudgeError, KeyError) as exc:
                self.usage.failures.append(f"{label}: {exc}")
        append(self.batch_manifest, {"batch_id": bid, "status": "collected",
                                     "n_succeeded": n_ok,
                                     "collected_at": datetime.now(UTC).isoformat()})
        _log.info("judge_batch_collected", batch_id=bid, succeeded=n_ok, total=len(ctxs))

    def resume_batches(self) -> int:
        """Collect every batch an earlier run submitted but did not finish."""
        open_ = self._open_batches()
        for row in open_.values():
            _log.info("judge_batch_resuming", batch_id=row["batch_id"])
            self._collect(row)
        return len(open_)

    def _submit(self, jobs: list[Job]) -> dict[str, Any]:
        pending = {"status": "pending", "model": self.model, "effort": self.effort,
                   "n_requests": len(jobs), "submitted_at": datetime.now(UTC).isoformat()}
        append(self.batch_manifest, pending)
        batch = self.client.messages.batches.create(requests=[
            {"custom_id": j.key, "params": self.params(j, cache_ttl="1h")} for j in jobs
        ])
        row = {**pending, "status": "submitted", "batch_id": batch.id,
               "requests": {j.key: j.ctx for j in jobs}}
        append(self.batch_manifest, row)
        self.usage.batches.append(batch.id)
        _log.info("judge_batch_submitted", batch_id=batch.id, n=len(jobs))
        return row

    def _run_batch(self, jobs: list[Job]) -> None:
        self.resume_batches()
        # Resuming may have filled some of these; never pay twice.
        todo = list({j.key: j for j in jobs if self.cached(j.key) is None}.values())
        for i in range(0, len(todo), _BATCH_CHUNK):
            self._collect(self._submit(todo[i:i + _BATCH_CHUNK]))

    # ---------- bulk ----------

    def _run(self, jobs: list[Job], workers: int, batch: bool = False) -> None:
        if batch:
            self._run_batch(jobs)
            return
        if not jobs:
            return
        # One call first, so the system prompt is in the cache before the
        # parallel calls start; otherwise each worker pays to write it.
        first, rest = jobs[0], jobs[1:]
        self._guarded(first.label, lambda: self._call(first))
        if not rest:
            _log.info("judge_progress", done=1, total=1)
            return
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(self._call, j): j.label for j in rest}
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

    def _guarded(self, label: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception as exc:  # keep going; report at the end
            self.usage.failures.append(f"{label}: {exc}")
            _log.warning("judge_call_failed", job=label, error=str(exc))

    def pending_scores(self, stories: list[Story], repeats: int) -> int:
        return sum(1 for s in stories for r in range(repeats)
                   if self.cached(self.score_key(s, r)) is None)

    def score_all(self, stories: list[Story], *, repeats: int = 1, workers: int = 4,
                  batch: bool = False) -> None:
        jobs = list({
            j.key: j for s in stories for r in range(repeats)
            if self.cached(self.score_key(s, r)) is None
            for j in [self.score_job(s, r)]
        }.values())
        self._run(jobs, workers, batch)

    @staticmethod
    def orders_for(pair: Pair, both_orders: bool) -> list[str]:
        return ["ab", "ba"] if both_orders else [blind_order(pair)]

    def pending_pairs(self, pairs: list[Pair], both_orders: bool) -> int:
        return sum(1 for p in pairs for o in self.orders_for(p, both_orders)
                   if self.cached(self.pair_key(p, o)) is None)

    def compare_all(self, pairs: list[Pair], *, both_orders: bool = True, workers: int = 4,
                    batch: bool = False) -> None:
        jobs = list({
            j.key: j for p in pairs for o in self.orders_for(p, both_orders)
            if self.cached(self.pair_key(p, o)) is None
            for j in [self.pair_job(p, o)]
        }.values())
        self._run(jobs, workers, batch)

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
