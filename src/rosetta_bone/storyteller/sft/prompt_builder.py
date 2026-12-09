"""THE strict-context contract.

This module is the only place that assembles prompts for Anthropic
generation calls. Everything depends on the system block being:

  1. Byte-stable across calls (so prompt caching works), and
  2. Faithful to the strict-context contract (so the synthetic data is
     actually grounded in the pillars rather than the frontier model's
     pretraining memory).

The snapshot test in tests/unit/test_prompt_builder.py is the alarm
bell for accidental regressions of (2). DO NOT WEAKEN THE LANGUAGE
WITHOUT UPDATING THE TEST.
"""

from __future__ import annotations

import importlib

from rosetta_bone.common.types import Chunk, Pillar

MIN_CHUNK_CHARS = 100

_DEFAULT_PERSONA_MODULE = "rosetta_bone.storyteller.sft.persona"


def _load_persona(module: str | None) -> str:
    """Import the configured persona module and return its PERSONA string.

    `None` resolves to the adult persona so callers that pre-date config
    routing (and the test suite) keep working unchanged.
    """
    return importlib.import_module(module or _DEFAULT_PERSONA_MODULE).PERSONA


_CONTRACT = """\
You write one (instruction, story) pair for fine-tuning a dog-POV
storyteller model.

The `instruction` MUST be a short user-style prompt (e.g., "Write a diary
entry about a trip to the vet from the dog's point of view.").

The `story` MUST be written from the dog's first-person sensory POV,
foregrounding scent, sound, and pheromonal cues over visual detail.

Ground the story strictly in the source material below. Do NOT invent
new science. Sensory mechanisms (volatile organic compounds, scent
plumes, vomeronasal cues, frequency-shifted hearing) MUST be drawn ONLY
from <science>. Voice and sentence rhythm MUST echo <style>.
Stimulus-to-reaction patterns MUST be plausible per <behavior>.

Return JSON only, with this shape:

  {"instruction": "...", "story": "..."}
"""

_CONTRACT_NO_RETRIEVAL = """\
You write one (instruction, story) pair for fine-tuning a dog-POV
storyteller model.

The `instruction` MUST be a short user-style prompt (e.g., "Write a diary
entry about a trip to the vet from the dog's point of view.").

The `story` MUST be written from the dog's first-person sensory POV,
foregrounding scent, sound, and pheromonal cues over visual detail.

Return JSON only, with this shape:

  {"instruction": "...", "story": "..."}
"""


# The fine-tuned model sees exactly one user turn: the instruction. Training
# and inference must use the same wording, so both go through
# format_instruction(): `sft merge` rewrites Claude's free-form instruction to
# it, and `generate` sends it at run time.
FORM_LABELS: dict[str, str] = {
    "diary": "diary entry",
    "vignette": "vignette",
    "short_story": "short story",
}


def format_instruction(stimulus: str, form: str = "diary") -> str:
    """The canonical user turn for a (stimulus, form) pair.

    Mirrors the shape Claude most often wrote for training pairs ("Write a
    short story from a dog's point of view about ...").
    """
    label = FORM_LABELS.get(form, form.replace("_", " "))
    article = "an" if label[:1].lower() in "aeiou" else "a"
    scene = stimulus.strip().rstrip(".")
    return f"Write {article} {label} from a dog's point of view about {scene}."


# How Claude should use a <reality> block. The truth is for the reader to
# infer; the dog never learns it, and the story never states it outright.
REALITY_NOTE = (
    "The <reality> block is what the human is truly doing. The dog does not "
    "know it and gets it wrong. Build the story on the gap: let the reader "
    "recognise the real activity from the dog's sensory details and the "
    "fixation object, but never explain it in the dog's voice."
)


def build_system_block(
    chunks: dict[Pillar, Chunk],
    *,
    persona_module: str | None = None,
) -> str:
    if not chunks:
        persona = _load_persona(persona_module)
        return (
            f"<persona>\n{persona}\n</persona>\n\n"
            f"<contract>\n{_CONTRACT_NO_RETRIEVAL}\n</contract>\n"
        )
    for pillar, chunk in chunks.items():
        if len(chunk.text) < MIN_CHUNK_CHARS:
            raise ValueError(
                f"Chunk for pillar {pillar.value} is too short "
                f"({len(chunk.text)} < {MIN_CHUNK_CHARS} chars). "
                "Strict-context contract requires substantive grounding."
            )
    sci = chunks[Pillar.SCIENCE].text
    sty = chunks[Pillar.STYLE].text
    beh = chunks[Pillar.BEHAVIOR].text
    persona = _load_persona(persona_module)
    return (
        f"<persona>\n{persona}\n</persona>\n\n"
        f"<contract>\n{_CONTRACT}\n</contract>\n\n"
        f"<science>\n{sci}\n</science>\n\n"
        f"<style>\n{sty}\n</style>\n\n"
        f"<behavior>\n{beh}\n</behavior>\n"
    )


def build_messages(
    chunks: dict[Pillar, Chunk],
    *,
    stimulus: str,
    angle: str,
    form: str,
    variation: int,
    persona_module: str | None = None,
    reality: str | None = None,
) -> list[dict[str, str]]:
    """Assemble the system+user messages for one Anthropic request.

    `stimulus` is the user-facing scene name; `angle` is the specific
    behavioral/emotional slice that drove FAISS retrieval for this
    request. Both are surfaced to Claude so it can write a story that
    is recognizably *this* version of the scene (not just any version).

    `reality` is an optional human-side truth block (see
    sft/household.py:render_reality). It goes in the user block, never
    the system block, so the cached system prefix stays byte-stable.
    """
    system = build_system_block(chunks, persona_module=persona_module)
    reality_block = ""
    if reality:
        reality_block = (
            f"<reality>\n{reality.strip()}\n</reality>\n"
            f"{REALITY_NOTE}\n"
        )
    user = (
        f'Stimulus: "{stimulus}".\n'
        f'Angle: "{angle}".\n'
        f"Form: {form}.\n"
        f"Variation index: {variation}.\n"
        f"{reality_block}"
        f"Return JSON only."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
