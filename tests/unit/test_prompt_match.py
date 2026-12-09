"""Training and inference must give the fine-tuned model the same user turn."""

import json
import sys
import types
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rosetta_bone.common.jsonl import iter_jsonl, write_all
from rosetta_bone.storyteller.cli import app
from rosetta_bone.storyteller.infer import generate as infer_generate
from rosetta_bone.storyteller.sft.generate import _slug
from rosetta_bone.storyteller.sft.merge import merge
from rosetta_bone.storyteller.sft.prompt_builder import FORM_LABELS, format_instruction
from rosetta_bone.storyteller.sft.stimuli import load_stimuli

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("form", "expected"), [
    ("diary", "Write a diary entry from a dog's point of view about the mailman arriving."),
    ("short_story", "Write a short story from a dog's point of view about the mailman arriving."),
    ("vignette", "Write a vignette from a dog's point of view about the mailman arriving."),
])
def test_format_instruction_per_form(form, expected):
    assert format_instruction("the mailman arriving", form) == expected


def test_format_instruction_never_leaks_raw_form_slug():
    # The old inference template produced "Write a short_story entry".
    for form in FORM_LABELS:
        assert "_" not in format_instruction("a ball", form)
    assert format_instruction("a ball", "limerick_poem").startswith("Write a limerick poem ")
    assert format_instruction("an empty bowl", "epic").startswith("Write an epic ")


def test_format_instruction_strips_trailing_period_and_space():
    assert format_instruction("  a thunderstorm. ", "diary").endswith("about a thunderstorm.")


@pytest.mark.parametrize("stimuli_file", ["stimuli.yaml", "stimuli-kids.yaml"])
def test_every_configured_form_has_a_label(stimuli_file):
    forms = {s.form for s in load_stimuli(REPO / "config" / stimuli_file)}
    assert forms <= set(FORM_LABELS)


def _merge_one(tmp_path: Path, *, stimulus: str, form: str, use_stimuli: bool = True):
    stim_path = tmp_path / "stimuli.yaml"
    stim_path.write_text(yaml.safe_dump([
        {"prompt": stimulus, "embed_queries": ["q0"], "variations_per_query": 1, "form": form},
    ]))
    batches = tmp_path / "batches"
    batches.mkdir()
    write_all(batches / "b.jsonl", [
        {"custom_id": f"pilot__{_slug(stimulus)}__a0__v0", "type": "succeeded",
         "text": json.dumps({
             "instruction": "Write a short story from a dog's point of view about stuff.",
             "story": "He goes away. He always goes away. I win."})},
        {"custom_id": "pilot__some-other-scene__a0__v0", "type": "succeeded",
         "text": json.dumps({"instruction": "Claude's own words.",
                             "story": "A different story about a squirrel and a fence."})},
    ])
    train_p, valid_p = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    stats = merge(batches_dir=batches, train_path=train_p, valid_path=valid_p,
                  stimuli_path=stim_path if use_stimuli else None)
    users = {r["messages"][1]["content"]: r["messages"][0]["content"]
             for r in list(iter_jsonl(train_p)) + list(iter_jsonl(valid_p))}
    return stats, users


@pytest.mark.parametrize("form", ["diary", "short_story", "vignette"])
def test_inference_prompt_equals_training_instruction(tmp_path: Path, form: str):
    """Roadmap done-criterion for rm-prompt-match."""
    stimulus = "the mailman arriving"
    stats, users = _merge_one(tmp_path, stimulus=stimulus, form=form)
    trained = users["He goes away. He always goes away. I win."]
    assert trained == infer_generate._format_prompt(stimulus, form)
    assert stats.canonical_instructions == 1
    assert stats.unattributed == 1
    # Unattributed rows keep Claude's text rather than being dropped.
    assert users["A different story about a squirrel and a fence."] == "Claude's own words."


def test_merge_without_stimuli_keeps_claude_instructions(tmp_path: Path):
    stats, users = _merge_one(tmp_path, stimulus="a bath", form="diary", use_stimuli=False)
    assert set(users.values()) == {
        "Write a short story from a dog's point of view about stuff.", "Claude's own words."}
    assert stats.canonical_instructions == 0


def test_generate_sends_canonical_prompt(monkeypatch):
    """generate() hands the chat template exactly format_instruction()'s text."""
    seen = {}

    class Tok:
        def apply_chat_template(self, msgs, **kw):
            seen["msgs"] = msgs
            return "PROMPT"

    fake_lm = types.ModuleType("mlx_lm")
    fake_lm.generate = lambda *a, **kw: "story"
    fake_su = types.ModuleType("mlx_lm.sample_utils")
    fake_su.make_sampler = lambda **kw: None
    fake_su.make_logits_processors = lambda **kw: None
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_su)
    monkeypatch.setattr(infer_generate, "load", lambda *a: (object(), Tok()))

    out = infer_generate.generate("a trip to the vet", form="short_story",
                                  config_path=REPO / "config" / "default.toml")
    assert out == "story"
    assert seen["msgs"] == [{"role": "user", "content":
        "Write a short story from a dog's point of view about a trip to the vet."}]


def test_sft_merge_help_documents_stimuli_flags():
    r = CliRunner().invoke(app, ["sft", "merge", "--help"])
    assert r.exit_code == 0
    assert "--stimuli" in r.output
    assert "--keep-claude-instructions" in r.output
