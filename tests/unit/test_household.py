from pathlib import Path

import pytest
from pydantic import ValidationError

from rosetta_bone.storyteller.sft.household import (
    MAX_STEPS,
    MIN_STEPS,
    HouseholdEvent,
    by_stimulus,
    load_household_events,
    render_reality,
)
from rosetta_bone.storyteller.sft.stimuli import load_stimuli

DEFAULT = Path("config/household_events.yaml")


def _event(**kw):
    base = dict(
        id="packing-suitcase",
        event="the human packing a suitcase",
        category="travel",
        steps=["a", "b", "c", "d"],
        fixation="the suitcase",
        cue="It smells of the closet.",
    )
    base.update(kw)
    return HouseholdEvent(**base)


def test_default_file_loads_about_sixty_events():
    events = load_household_events(DEFAULT)
    assert 55 <= len(events) <= 70
    assert len({e.id for e in events}) == len(events)
    assert all(MIN_STEPS <= len(e.steps) <= MAX_STEPS for e in events)


def test_default_related_stimuli_exist_in_stimuli_yaml():
    prompts = {s.prompt for s in load_stimuli(Path("config/stimuli.yaml"))}
    events = load_household_events(DEFAULT)
    missing = {
        (e.id, s) for e in events for s in e.related_stimuli if s not in prompts
    }
    assert not missing


def test_default_events_are_mostly_new_scenes():
    # The set exists to add human activities the stimuli do not cover.
    prompts = {s.prompt for s in load_stimuli(Path("config/stimuli.yaml"))}
    events = load_household_events(DEFAULT)
    assert not {e.event for e in events} & prompts


@pytest.mark.parametrize("n", [MIN_STEPS - 1, MAX_STEPS + 1])
def test_step_count_bounds(n):
    with pytest.raises(ValidationError):
        _event(steps=[f"s{i}" for i in range(n)])


def test_rejects_bad_id_and_unknown_category():
    with pytest.raises(ValidationError):
        _event(id="Packing Suitcase")
    with pytest.raises(ValidationError):
        _event(category="space")


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "events.yaml"
    entry = (
        "- id: a\n  event: x\n  category: chores\n"
        "  steps: [a, b, c, d]\n  fixation: f\n  cue: c\n"
    )
    p.write_text(entry + entry)
    with pytest.raises(ValidationError, match="duplicate"):
        load_household_events(p)


def test_by_stimulus_indexes_related_prompts():
    a = _event(id="a", related_stimuli=["the doorbell ringing"])
    b = _event(id="b", related_stimuli=["the doorbell ringing", "x"])
    idx = by_stimulus([a, b])
    assert [e.id for e in idx["the doorbell ringing"]] == ["a", "b"]
    assert [e.id for e in idx["x"]] == ["b"]


def test_render_reality_lists_numbered_steps():
    text = render_reality(_event())
    assert text.startswith("What the human is really doing: the human packing a suitcase.")
    assert "\n1. a\n2. b\n3. c\n4. d\n" in text
    assert "What the dog fixates on: the suitcase." in text
    assert text.endswith("What reaches the dog first: It smells of the closet.")


def test_reality_selector_rotates_by_variation_and_skips_unrelated():
    from rosetta_bone.storyteller.sft.household import reality_selector

    a = _event(id="a", event="event a", related_stimuli=["the doorbell ringing"])
    b = _event(id="b", event="event b", related_stimuli=["the doorbell ringing"])
    select = reality_selector([a, b])
    assert "event a" in select("the doorbell ringing", 0)
    assert "event b" in select("the doorbell ringing", 1)
    assert "event a" in select("the doorbell ringing", 2)
    assert select("a squirrel on the fence", 0) is None


def test_default_set_attaches_to_real_stimuli():
    from rosetta_bone.storyteller.sft.household import reality_selector

    select = reality_selector(load_household_events(DEFAULT))
    stimuli = load_stimuli(Path("config/stimuli.yaml"))
    hits = [s.prompt for s in stimuli if select(s.prompt, 0)]
    assert len(hits) >= 20
