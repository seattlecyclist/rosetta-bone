"""Tests for the pre-training stats inspector."""

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from rosetta_bone.common.jsonl import write_all
from rosetta_bone.storyteller.cli import app
from rosetta_bone.storyteller.sft.merge import _hash_text
from rosetta_bone.storyteller.sft.stats import (
    _build_attribution_map,
    _count_persona_violations,
    _custom_id_parts,
    _quantiles,
    compute_stats,
    count_corpus_tokens,
    format_stats_table,
)
from rosetta_bone.storyteller.sft.stimuli import Stimulus

runner = CliRunner()


def test_custom_id_parts_roundtrip():
    parsed = _custom_id_parts("pilot__the-mailman-arriving__a0__v2")
    assert parsed == ("pilot", "the-mailman-arriving", 0, 2)


def test_custom_id_parts_handles_phase_with_separator():
    parsed = _custom_id_parts("pilot__v2__the-mailman-arriving__a1__v0")
    assert parsed == ("pilot__v2", "the-mailman-arriving", 1, 0)


def test_custom_id_parts_rejects_malformed():
    assert _custom_id_parts("malformed") is None
    assert _custom_id_parts("p__slug__xN__v0") is None
    assert _custom_id_parts("p__slug__a0__notavar") is None


def test_build_attribution_map():
    stims = [
        Stimulus(
            prompt="the mailman arriving",
            embed_queries=["aggressive at door", "hiding from mailman"],
            variations_per_query=2,
            form="diary",
        ),
        Stimulus(
            prompt="a trip to the vet",
            embed_queries=["anxious in waiting room"],
            variations_per_query=1,
            form="vignette",
        ),
    ]
    m = _build_attribution_map(stims)
    assert m[("the-mailman-arriving", 0)] == (
        "the mailman arriving", "aggressive at door", "diary",
    )
    assert m[("the-mailman-arriving", 1)] == (
        "the mailman arriving", "hiding from mailman", "diary",
    )
    assert m[("a-trip-to-the-vet", 0)] == (
        "a trip to the vet", "anxious in waiting room", "vignette",
    )


def test_count_persona_violations_finds_known_markers():
    assert _count_persona_violations("just normal prose") == 0
    assert _count_persona_violations(
        "a vast olfactory plume arrived from everywhere"
    ) >= 1
    assert _count_persona_violations("I contemplated the meaning") >= 1


def test_quantiles_handles_empty_and_one_element():
    assert _quantiles([]) == {"p10": 0, "p50": 0, "p90": 0, "max": 0}
    assert _quantiles([42]) == {"p10": 42, "p50": 42, "p90": 42, "max": 42}


def test_quantiles_basic():
    q = _quantiles(list(range(1, 101)))
    assert q["p50"] == 50
    assert q["p10"] <= 11 and q["p10"] >= 9
    assert q["p90"] >= 89
    assert q["max"] == 100


def _seed_corpus(tmp_path: Path) -> dict[str, Path]:
    """Create a minimal batches dir + train/valid + stimuli yaml."""
    stim_path = tmp_path / "stimuli.yaml"
    stim_path.write_text(yaml.safe_dump([
        {"prompt": "the vet", "embed_queries": ["anxious", "treat"],
         "variations_per_query": 2, "form": "diary"},
    ]))

    batches_dir = tmp_path / "batches"
    batches_dir.mkdir()
    # 5 raw rows: 2 unique stories survive (one row repeats a story under a
    # different instruction, one is errored, one is invalid JSON).
    write_all(batches_dir / "b1.jsonl", [
        # Kept pair
        {"custom_id": "p__the-vet__a0__v0", "type": "succeeded",
         "text": json.dumps({"instruction": "I1 anxious", "story": "S1 anxious story"})},
        # Same story text as the first row - merge will dedupe
        {"custom_id": "p__the-vet__a0__v1", "type": "succeeded",
         "text": json.dumps({"instruction": "I1b anxious", "story": "S1 anxious story"})},
        # Different angle, kept
        {"custom_id": "p__the-vet__a1__v0", "type": "succeeded",
         "text": json.dumps({"instruction": "I2 treat", "story": "S2 treat story"})},
        # Errored
        {"custom_id": "p__the-vet__a1__v1", "type": "errored", "error": "boom"},
        # Invalid JSON
        {"custom_id": "p__the-vet__a0__v0", "type": "succeeded",
         "text": "not even close to JSON"},
    ])

    train_path = tmp_path / "train.jsonl"
    valid_path = tmp_path / "valid.jsonl"
    write_all(train_path, [
        {"messages": [{"role": "user", "content": "I1 anxious"},
                      {"role": "assistant", "content": "S1 anxious story"}]},
    ])
    write_all(valid_path, [
        {"messages": [{"role": "user", "content": "I2 treat"},
                      {"role": "assistant", "content": "S2 treat story"}]},
    ])

    return {
        "stimuli": stim_path,
        "batches_dir": batches_dir,
        "train": train_path,
        "valid": valid_path,
    }


def test_compute_stats_summary_and_per_stimulus(tmp_path: Path):
    paths = _seed_corpus(tmp_path)
    stats = compute_stats(
        batches_dir=paths["batches_dir"],
        train_path=paths["train"],
        valid_path=paths["valid"],
        stimuli_path=paths["stimuli"],
    )

    s = stats["summary"]
    assert s["n_raw"] == 5
    assert s["n_errored"] == 1
    assert s["n_invalid_json"] == 1
    assert s["n_generated_valid"] == 3   # 5 - 1 errored - 1 invalid
    assert s["n_unique"] == 2            # repeated S1 story got deduped at merge

    ps = stats["per_stimulus"]
    assert len(ps) == 1
    vet = ps[0]
    assert vet["stimulus"] == "the vet"
    assert vet["n_generated"] == 3
    assert vet["n_unique"] == 2

    # Per-angle: a0 had 2 generated, 1 unique (dup dropped); a1 had 1, 1 unique.
    angles_by_text = {a["angle"]: a for a in vet["angles"]}
    assert angles_by_text["anxious"]["n_generated"] == 2
    assert angles_by_text["anxious"]["n_unique"] == 1
    assert angles_by_text["treat"]["n_generated"] == 1
    assert angles_by_text["treat"]["n_unique"] == 1


def test_count_corpus_tokens_sums_both_turns(tmp_path: Path):
    p = tmp_path / "train.jsonl"
    write_all(p, [
        {"messages": [
            {"role": "user", "content": "short instruction"},
            {"role": "assistant", "content": "a longer story with several words"},
        ]},
        {"messages": [
            {"role": "user", "content": "another instruction"},
            {"role": "assistant", "content": "another story body"},
        ]},
    ])
    counts = count_corpus_tokens(p)
    assert counts["n_pairs"] == 2
    assert counts["user"] > 0
    assert counts["assistant"] > counts["user"]
    assert counts["total"] == counts["user"] + counts["assistant"]


def test_count_corpus_tokens_handles_missing_file(tmp_path: Path):
    # File that doesn't exist returns zeros (iter_jsonl yields nothing).
    counts = count_corpus_tokens(tmp_path / "nope.jsonl")
    assert counts == {"n_pairs": 0, "user": 0, "assistant": 0, "total": 0}


def test_compute_stats_includes_corpus_tokens_block(tmp_path: Path):
    paths = _seed_corpus(tmp_path)
    stats = compute_stats(
        batches_dir=paths["batches_dir"],
        train_path=paths["train"],
        valid_path=paths["valid"],
        stimuli_path=paths["stimuli"],
    )
    ct = stats["corpus_tokens"]
    assert "train" in ct and "valid" in ct
    assert ct["train"]["n_pairs"] == 1
    assert ct["valid"]["n_pairs"] == 1
    assert ct["train"]["assistant"] > 0
    assert ct["train_plus_valid_assistant"] == (
        ct["train"]["assistant"] + ct["valid"]["assistant"]
    )


def test_format_stats_table_renders_known_sections(tmp_path: Path):
    paths = _seed_corpus(tmp_path)
    stats = compute_stats(
        batches_dir=paths["batches_dir"],
        train_path=paths["train"],
        valid_path=paths["valid"],
        stimuli_path=paths["stimuli"],
    )
    out = format_stats_table(stats)
    assert "SUMMARY" in out
    assert "CORPUS SIZE" in out
    assert "assistant=" in out
    assert "PER-STIMULUS" in out
    assert "PER-ANGLE" in out
    assert "the vet" in out


def test_sft_stats_help_documents_options():
    r = runner.invoke(app, ["sft", "stats", "--help"])
    assert r.exit_code == 0
    assert "--output" in r.output
    assert "--stimuli" in r.output


def test_sft_help_lists_stats_subcommand():
    r = runner.invoke(app, ["sft", "--help"])
    assert r.exit_code == 0
    assert "stats" in r.output


def test_kept_hashes_uses_same_normalization_as_merge():
    """The stats joiner must use merge's _hash_text so the
    kept-vs-not bookkeeping matches what actually got written
    to train/valid."""
    # If anyone changes _hash_text's normalization, this test
    # will fail and stats will drift from merge.
    assert _hash_text("  I am a story  ") == _hash_text("i am a STORY")


def test_compute_stats_agrees_with_merge_on_shared_instructions(tmp_path: Path):
    """End to end: stories sharing an instruction are counted as unique."""
    from rosetta_bone.storyteller.sft.merge import merge

    stim_path = tmp_path / "stimuli.yaml"
    stim_path.write_text(yaml.safe_dump([
        {"prompt": "the vet", "embed_queries": ["anxious"],
         "variations_per_query": 3, "form": "diary"},
    ]))
    batches_dir = tmp_path / "batches"
    batches_dir.mkdir()
    same = "Write a short story from a dog's point of view about the vet."
    write_all(batches_dir / "b1.jsonl", [
        {"custom_id": f"p__the-vet__a0__v{i}", "type": "succeeded",
         "text": json.dumps({"instruction": same, "story": st})}
        for i, st in enumerate([
            "The table is cold. I am brave. I am not brave.",
            "I smelled the other dogs on the floor and decided to be a rug.",
            "The table is cold. I am brave. I am not brave.",
        ])
    ])
    train_p, valid_p = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    m = merge(batches_dir=batches_dir, train_path=train_p, valid_path=valid_p)
    stats = compute_stats(batches_dir=batches_dir, train_path=train_p,
                          valid_path=valid_p, stimuli_path=stim_path)
    assert m.kept == 2
    assert stats["summary"]["n_unique"] == 2
    assert stats["summary"]["n_generated_valid"] == 3
