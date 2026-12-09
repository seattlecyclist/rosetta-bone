"""Merge raw batch results → train.jsonl + valid.jsonl (mlx-lm chat format).

- Validate that each assistant text is JSON with {instruction, story}.
- Dedup on the story text: exact copies (after whitespace/case
  normalisation) and near-copies (word 5-gram Jaccard similarity at or
  above `near_dup_threshold`). Earlier versions hashed the instruction
  instead, which threw away distinct stories whose one-line instructions
  happened to match (54 of 360 in the v9 batch).
- If `stimuli_path` is given, replace Claude's free-form instruction with
  the canonical `format_instruction(stimulus, form)` so the trained model
  sees the same user turn at training and inference time. The stimulus is
  recovered from each row's custom_id.
- Split 90/10 (configurable, seeded) into train/valid.
- Compute a 5-gram grounding stat against the science chunk for the merge
  log; warn if average ratio falls below 30%.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from rosetta_bone.common.jsonl import iter_jsonl, write_all
from rosetta_bone.common.logging import get_logger
from rosetta_bone.storyteller.sft.cost import Usage, sum_usage
from rosetta_bone.storyteller.sft.generate import _custom_id_parts, _slug
from rosetta_bone.storyteller.sft.prompt_builder import format_instruction
from rosetta_bone.storyteller.sft.stimuli import load_stimuli

_log = get_logger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_REQUIRED_KEYS = {"instruction", "story"}


DEFAULT_NEAR_DUP_THRESHOLD = 0.5
_SHINGLE_N = 5


@dataclass
class MergeStats:
    kept: int
    deduped: int
    dropped_invalid: int
    # Kept stories whose instruction text matches another kept story's.
    # Informational: these were dropped by the old instruction-hash dedup.
    shared_instruction: int = 0
    # Instructions rewritten to the canonical template / rows left as-is
    # because their custom_id did not match a stimulus. Zero when merge runs
    # without stimuli_path.
    canonical_instructions: int = 0
    unattributed: int = 0


def parse_assistant_json(text: str) -> dict | None:
    if not text:
        return None
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not _REQUIRED_KEYS.issubset(obj):
        return None
    return {k: obj[k] for k in _REQUIRED_KEYS}


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _hash_text(s: str) -> str:
    """SHA-1 of whitespace- and case-normalised text."""
    return hashlib.sha1(_normalize(s).encode()).hexdigest()


def _shingles(s: str, n: int = _SHINGLE_N) -> frozenset[tuple[str, ...]]:
    toks = re.findall(r"\w+", s.lower())
    return frozenset(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))


def story_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the two stories' word 5-gram sets (0 to 1)."""
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return 1.0 if _normalize(a) == _normalize(b) else 0.0
    return len(sa & sb) / len(sa | sb)


class StoryDeduper:
    """Decide, story by story in arrival order, whether it is new.

    A story is a duplicate when its normalised text matches an earlier kept
    story exactly, or when its word 5-gram Jaccard similarity with an earlier
    kept story is at or above `threshold`. An inverted index on shingles keeps
    this close to linear: only kept stories sharing at least one shingle are
    compared.
    """

    def __init__(self, threshold: float = DEFAULT_NEAR_DUP_THRESHOLD) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"near-duplicate threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold
        self._hashes: set[str] = set()
        self._kept: list[frozenset[tuple[str, ...]]] = []
        self._index: dict[tuple[str, ...], list[int]] = {}
        self.n_exact = 0
        self.n_near = 0

    def add(self, story: str) -> bool:
        """Return True and remember the story if it is new; False if a duplicate."""
        h = _hash_text(story)
        if h in self._hashes:
            self.n_exact += 1
            return False
        sh = _shingles(story)
        if sh and self.threshold < 1.0:
            overlap: dict[int, int] = {}
            for g in sh:
                for idx in self._index.get(g, ()):
                    overlap[idx] = overlap.get(idx, 0) + 1
            for idx, inter in overlap.items():
                union = len(sh) + len(self._kept[idx]) - inter
                if inter / union >= self.threshold:
                    self.n_near += 1
                    return False
        self._hashes.add(h)
        idx = len(self._kept)
        self._kept.append(sh)
        for g in sh:
            self._index.setdefault(g, []).append(idx)
        return True


def grounding_5gram_ratio(story: str, science_text: str) -> float:
    """Fraction of 5-grams in story that also appear in science_text."""
    def grams(s: str) -> set[tuple[str, ...]]:
        toks = re.findall(r"\w+", s.lower())
        return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}

    sg = grams(story)
    if not sg:
        return 0.0
    cg = grams(science_text)
    return len(sg & cg) / len(sg)


def _instruction_lookup(stimuli_path: Path):
    """custom_id -> canonical instruction, or None when it can't be attributed."""
    by_slug = {_slug(s.prompt): format_instruction(s.prompt, s.form)
               for s in load_stimuli(stimuli_path)}

    def lookup(custom_id: str) -> str | None:
        parts = _custom_id_parts(custom_id)
        return by_slug.get(parts[1]) if parts else None

    return lookup


def merge(
    *,
    batches_dir: Path,
    train_path: Path,
    valid_path: Path,
    valid_fraction: float = 0.1,
    seed: int = 1337,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    stimuli_path: Path | None = None,
) -> MergeStats:
    instr_for = _instruction_lookup(stimuli_path) if stimuli_path else None
    rows: list[dict] = []
    deduper = StoryDeduper(near_dup_threshold)
    dropped = 0
    usages: list[Usage] = []
    for batch_file in sorted(batches_dir.glob("*.jsonl")):
        for row in iter_jsonl(batch_file):
            if row.get("type") != "succeeded":
                dropped += 1
                continue
            if "usage" in row:
                usages.append(Usage(**row["usage"]))
            parsed = parse_assistant_json(row.get("text", ""))
            if parsed is None:
                dropped += 1
                continue
            if deduper.add(parsed["story"]):
                parsed["custom_id"] = row.get("custom_id", "")
                rows.append(parsed)

    instr_counts: dict[str, int] = {}
    for p in rows:
        k = _hash_text(p["instruction"])
        instr_counts[k] = instr_counts.get(k, 0) + 1
    shared_instruction = sum(c for c in instr_counts.values() if c > 1)

    canonical = unattributed = 0
    if instr_for is not None:
        for p in rows:
            new = instr_for(p["custom_id"])
            if new is None:
                unattributed += 1
            else:
                p["instruction"] = new
                canonical += 1
        if unattributed:
            _log.warning(
                "merge_unattributed_rows",
                n=unattributed,
                hint="custom_id did not match any stimulus; check --stimuli",
            )

    rng = random.Random(seed)
    rng.shuffle(rows)
    n_valid = max(1, int(len(rows) * valid_fraction)) if rows else 0
    valid_rows = rows[:n_valid]
    train_rows = rows[n_valid:]

    def to_chat(p: dict) -> dict:
        return {"messages": [
            {"role": "user", "content": p["instruction"]},
            {"role": "assistant", "content": p["story"]},
        ]}

    write_all(train_path, [to_chat(p) for p in train_rows])
    write_all(valid_path, [to_chat(p) for p in valid_rows])

    stats = MergeStats(
        kept=len(rows),
        deduped=deduper.n_exact + deduper.n_near,
        dropped_invalid=dropped,
        shared_instruction=shared_instruction,
        canonical_instructions=canonical,
        unattributed=unattributed,
    )
    totals = sum_usage(usages) if usages else None
    _log.info(
        "merge_done",
        **stats.__dict__,
        deduped_exact=deduper.n_exact,
        deduped_near=deduper.n_near,
        near_dup_threshold=near_dup_threshold,
        n_train=len(train_rows),
        n_valid=len(valid_rows),
        total_input_tokens=totals.input_tokens if totals else 0,
        total_output_tokens=totals.output_tokens if totals else 0,
        total_cache_read_input_tokens=totals.cache_read_input_tokens if totals else 0,
    )
    return stats
