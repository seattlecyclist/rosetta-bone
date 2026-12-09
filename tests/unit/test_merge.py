import json
from pathlib import Path

import pytest

from rosetta_bone.common.jsonl import iter_jsonl, write_all
from rosetta_bone.storyteller.sft.merge import (
    StoryDeduper,
    grounding_5gram_ratio,
    merge,
    parse_assistant_json,
    story_similarity,
)

_LONG_STORY = (
    "The door opened and a cold smell came in with the man. I knew that smell. "
    "It was the smell of the place with the hard table. I went under the chair. "
    "The chair is a good place because nobody has ever found me there. "
    "He found me there. He said my name in the soft voice."
)


def test_parse_valid_json():
    pair = parse_assistant_json('{"instruction":"i","story":"s"}')
    assert pair == {"instruction": "i", "story": "s"}


def test_parse_with_surrounding_text():
    raw = 'Here is the JSON: {"instruction":"i","story":"s"} thanks!'
    pair = parse_assistant_json(raw)
    assert pair == {"instruction": "i", "story": "s"}


def test_parse_invalid_returns_none():
    assert parse_assistant_json("not json") is None
    assert parse_assistant_json('{"missing_keys":1}') is None


def test_merge_dedupes_and_splits(tmp_path: Path):
    batches_dir = tmp_path / "batches"
    batches_dir.mkdir()
    write_all(batches_dir / "b1.jsonl", [
        {"custom_id": "p::a::0", "type": "succeeded",
         "text": json.dumps({"instruction": "I1", "story": "S1"})},
        # Same story, different instruction and spacing/case: a duplicate.
        {"custom_id": "p::a::1", "type": "succeeded",
         "text": json.dumps({"instruction": "I1 again", "story": "  s1 "})},
        {"custom_id": "p::b::0", "type": "succeeded",
         "text": json.dumps({"instruction": "I2", "story": "S2"})},
        {"custom_id": "p::c::0", "type": "errored", "error": "boom"},
    ])

    train_p = tmp_path / "train.jsonl"
    valid_p = tmp_path / "valid.jsonl"
    stats = merge(batches_dir=batches_dir, train_path=train_p, valid_path=valid_p,
                  valid_fraction=0.5, seed=42)
    rows = list(iter_jsonl(train_p)) + list(iter_jsonl(valid_p))
    assert len(rows) == 2
    assert stats.kept == 2
    assert stats.dropped_invalid >= 1
    assert stats.deduped == 1
    assert all("messages" in r for r in rows)


def test_grounding_5gram_ratio_high_when_overlap():
    science_text = "the vomeronasal organ in dogs detects volatile compounds"
    story = "the dog used the vomeronasal organ in dogs detects volatile compounds today"
    assert grounding_5gram_ratio(story, science_text) > 0


def test_grounding_5gram_ratio_zero_when_no_overlap():
    assert grounding_5gram_ratio("totally unrelated text",
                                 "different content entirely") == 0.0


def _batch(tmp_path: Path, pairs: list[tuple[str, str]]) -> Path:
    batches_dir = tmp_path / "batches"
    batches_dir.mkdir()
    write_all(batches_dir / "b1.jsonl", [
        {"custom_id": f"p::x::{i}", "type": "succeeded",
         "text": json.dumps({"instruction": ins, "story": st})}
        for i, (ins, st) in enumerate(pairs)
    ])
    return batches_dir


def _run(tmp_path: Path, batches_dir: Path, **kw):
    train_p, valid_p = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    stats = merge(batches_dir=batches_dir, train_path=train_p, valid_path=valid_p,
                  valid_fraction=0.5, seed=1, **kw)
    rows = list(iter_jsonl(train_p)) + list(iter_jsonl(valid_p))
    return stats, rows


def test_merge_keeps_distinct_stories_that_share_an_instruction(tmp_path: Path):
    """The v9 bug: two different stories under the same instruction must both survive."""
    batches_dir = _batch(tmp_path, [
        ("Write a short story from a dog's point of view about the mailman.",
         "He goes away. He always goes away. I have always been the dog who wins."),
        ("Write a short story from a dog's point of view about the mailman.",
         "I hid behind the couch. The couch was my hero today. I lay facing the wall."),
    ])
    stats, rows = _run(tmp_path, batches_dir)
    assert stats.kept == 2
    assert stats.deduped == 0
    assert stats.shared_instruction == 2
    stories = {r["messages"][1]["content"] for r in rows}
    assert len(stories) == 2


def test_merge_drops_near_copy_story(tmp_path: Path):
    near = _LONG_STORY.replace("soft voice", "gentle voice")
    assert story_similarity(_LONG_STORY, near) >= 0.5
    batches_dir = _batch(tmp_path, [("A", _LONG_STORY), ("B", near), ("C", "Bacon. Bacon. Bacon.")])
    stats, rows = _run(tmp_path, batches_dir)
    assert stats.kept == 2
    assert stats.deduped == 1
    stories = {r["messages"][1]["content"] for r in rows}
    assert _LONG_STORY in stories  # first occurrence wins
    assert near not in stories


def test_merge_threshold_one_only_drops_exact_copies(tmp_path: Path):
    near = _LONG_STORY.replace("soft voice", "gentle voice")
    batches_dir = _batch(tmp_path, [("A", _LONG_STORY), ("B", near), ("C", _LONG_STORY)])
    stats, _ = _run(tmp_path, batches_dir, near_dup_threshold=1.0)
    assert stats.kept == 2
    assert stats.deduped == 1


def test_story_similarity_bounds():
    assert story_similarity(_LONG_STORY, _LONG_STORY) == 1.0
    assert story_similarity(_LONG_STORY, "Something else entirely about a squirrel.") == 0.0
    # Too short for a 5-gram: falls back to normalised equality.
    assert story_similarity("Bark.", " bark. ") == 1.0
    assert story_similarity("Bark.", "Woof.") == 0.0


def test_deduper_counts_exact_and_near_separately():
    d = StoryDeduper(0.5)
    assert d.add(_LONG_STORY) is True
    assert d.add(_LONG_STORY.upper()) is False
    assert d.add(_LONG_STORY.replace("chair", "table", 1)) is False
    assert d.add("A completely different story about a ball in the park today.") is True
    assert (d.n_exact, d.n_near) == (1, 1)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_deduper_rejects_bad_threshold(bad):
    with pytest.raises(ValueError):
        StoryDeduper(bad)
