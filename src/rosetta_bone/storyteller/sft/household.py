"""Load the human-side reality set (config/household_events.yaml).

Each event records what the human is really doing, as literal steps,
plus the object a dog would fixate on and the first smell or sound
that reaches it. Stories get funnier when the dog's theory sits
against a fixed truth instead of one Claude invents per request.

This module loads and validates the data, renders an event as a
plain-text block, and picks the event for a request. The block reaches
Claude through prompt_builder.build_messages(reality=...), enabled by
`sft generate --household config/household_events.yaml`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Category = Literal[
    "admin",
    "chores",
    "garden",
    "kitchen",
    "leisure",
    "personal",
    "repairs",
    "seasonal",
    "social",
    "tech",
    "travel",
    "work",
]

MIN_STEPS = 4
MAX_STEPS = 6

_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class HouseholdEvent(BaseModel):
    id: str
    event: str
    category: Category
    steps: list[str] = Field(min_length=MIN_STEPS, max_length=MAX_STEPS)
    fixation: str
    cue: str
    related_stimuli: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _kebab_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"id must be kebab-case, got {v!r}")
        return v

    @field_validator("event", "fixation", "cue")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("steps")
    @classmethod
    def _non_empty_steps(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("steps entries must be non-empty strings")
        return v


class _EventFile(BaseModel):
    events: list[HouseholdEvent]

    @model_validator(mode="after")
    def _unique_ids(self) -> _EventFile:
        seen: set[str] = set()
        for e in self.events:
            if e.id in seen:
                raise ValueError(f"duplicate household event id {e.id!r}")
            seen.add(e.id)
        return self


def load_household_events(path: Path) -> list[HouseholdEvent]:
    raw = yaml.safe_load(path.read_text()) or []
    return _EventFile.model_validate({"events": raw}).events


def by_stimulus(events: list[HouseholdEvent]) -> dict[str, list[HouseholdEvent]]:
    """Index events by the stimuli.yaml prompts they declare as related."""
    out: dict[str, list[HouseholdEvent]] = {}
    for e in events:
        for s in e.related_stimuli:
            out.setdefault(s, []).append(e)
    return out


def reality_selector(
    events: list[HouseholdEvent],
) -> Callable[[str, int], str | None]:
    """Build a `reality_fn` for sft/generate.py:plan_batch.

    A stimulus with related events gets one of them per request,
    rotating by variation index so the choice is deterministic and
    spread evenly. A stimulus with none gets None (unchanged request).
    """
    index = by_stimulus(events)

    def select(stimulus: str, variation: int) -> str | None:
        related = index.get(stimulus)
        if not related:
            return None
        return render_reality(related[variation % len(related)])

    return select


def render_reality(event: HouseholdEvent) -> str:
    """Render one event as a plain-text block for a generation request.

    The wording states the truth only. It leaves the dog's
    misreading to the persona and the angle.
    """
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(event.steps, 1))
    return (
        f"What the human is really doing: {event.event}.\n"
        f"{steps}\n"
        f"What the dog fixates on: {event.fixation}.\n"
        f"What reaches the dog first: {event.cue}"
    )
