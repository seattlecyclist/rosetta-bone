"""The judging rubric: system prompts and JSON schemas.

Bump RUBRIC_VERSION whenever the wording or the schema changes. The
version is part of every cache key, so old verdicts are never mixed
with new ones.
"""

from __future__ import annotations

import importlib
from typing import Any

RUBRIC_VERSION = "2026-12-09.1"

DEFAULT_PERSONA_MODULE = "rosetta_bone.storyteller.sft.persona"

# Slugs match docs/comedic-modes.md, in the same order.
COMEDIC_MODES: tuple[str, ...] = (
    "delusion",       # 1. Delusions of grandeur
    "coward",         # 2. Cowardly deflation
    "absurd",         # 3. Absurd logic & distraction
    "rationalizer",   # 4. Bizarre rationalizer
    "dissociator",    # 5. Coping through dissociation
)

LEAD_SENSES: tuple[str, ...] = ("sound", "smell", "both", "sight", "other", "none")
REPETITION_LEVELS: tuple[str, ...] = ("none", "comic", "mild_loop", "severe_loop")
SCALE_FIELDS: tuple[str, ...] = ("voice", "humor", "coherence")

_RUBRIC = """\
You are a strict, consistent judge of short fiction written by a small
fine-tuned language model. Every story is meant to be narrated by a dog,
in the voice described in <target_voice>. You score one story at a time
against the rubric below. Score what is on the page, not what the writer
may have intended. The same story must always get the same scores, so
anchor every number to the descriptions here, not to other stories.

<comedic_modes>
Tag every mode that clearly drives at least one beat of the story.
Tag none if the story is not trying to be funny in any of these ways.
- delusion: the dog has invented a job, authority or special status and
  performs it gravely ("I have always been the dog who keeps the couch safe").
- coward: the dog commits to bravery or builds dread, then bails, usually
  with a dignified spin ("The couch was my hero today").
- absurd: free association, hyper-fixation on an irrelevant detail, or an
  off-axis deduction delivered as obvious ("HAM. That is the most important
  part right now").
- rationalizer: a mistaken premise stated as fact, often with a casual
  embarrassing aside ("At first I thought he was grilling a whole sock. I know.").
- dissociator: the dog refuses to engage, pivots away, or chooses inner
  peace as defiance ("I will think about bacon instead").
primary_mode is the single mode that carries the most weight, or "none".
</comedic_modes>

<lead_sense>
Which sense the narration reaches for first when the stimulus arrives:
sound, smell, both (in the same beat), sight, other (touch, taste, body),
or none (no sensory detail at all). sense_order_fits is true when the
order matches the rule in <target_voice>: sound leads when the source is
at a distance, smell leads when it is close, both for events with a body.
If the voice spec has no such rule, true when the lead sense is plausible
for a dog.
</lead_sense>

<glitches>
Copy, verbatim, each stretch of text that no human writer would produce:
words in a foreign script or language (Korean, Czech, Cyrillic...),
code identifiers (OptionsResolver, camelCase or snake_case tokens), chat
template or markup tokens, mid-word truncation, garbled spelling that is
not a deliberate dog-ism. A deliberate misspelling for comedy ("BAKON")
is not a glitch. Return an empty list when there are none.
</glitches>

<repetition>
- none: no noticeable repeated phrases.
- comic: repetition used on purpose for rhythm or comedy ("Bacon. Bacon.
  BACON."), as the voice asks for.
- mild_loop: a phrase or sentence recurs more than the joke needs; the
  story starts to circle.
- severe_loop: the text gets stuck repeating itself, or ends in a loop.
</repetition>

<wink>
winks is true if the dog ever shows awareness that it is being funny,
speaks to the reader as a comedian would, explains the joke, or reasons
with human-level sophistication about its own mistakes. The voice spec
says: the dog is sincere, the reader is the one laughing. Quote the
worst line in wink_quote, or "" when winks is false.
</wink>

<scales>
Integers from 1 to 5.
voice: fidelity to <target_voice>.
  1 = a human narrator, or the wrong register throughout.
  2 = mostly the wrong register, with flashes of the dog.
  3 = recognisably the dog, with clear lapses (long reflective sentences,
      fancy words, metaphors).
  4 = the dog throughout, one or two small lapses.
  5 = indistinguishable from the best examples in the spec.
humor: how funny it is to an adult reader who likes this kind of comedy.
  1 = not funny or not trying. 2 = one weak beat. 3 = a couple of real
  smiles. 4 = consistently funny, at least one line worth quoting.
  5 = laugh-out-loud, several quotable lines.
coherence: does it hold together as a short piece about the stimulus.
  1 = incoherent or off-topic. 2 = loses the thread. 3 = mostly holds,
  some non sequiturs that are not jokes. 4 = clear arc with a minor
  wobble. 5 = tight, with a landing at the end.
</scales>

<overall>
An integer from 1 to 10: how much you would want this story in a
collection of the model's best work. Glitches and loops pull it down
hard: any glitch caps overall at 5, a severe loop caps it at 3.
</overall>

on_prompt is true when the story is recognisably about the given stimulus.
rationale: at most two sentences naming the main reason for the overall score.

<target_voice>
{persona}
</target_voice>
"""

_PAIRWISE = """\
You compare two short stories written by small fine-tuned language models.
Both answer the same prompt and both are meant to be narrated by a dog in
the voice described in <target_voice>. Decide which story is better
overall, as a reader who wants this exact voice and comedy: funnier in the
dog's sincere, confidently wrong way, truer to the voice, more coherent,
and free of glitch tokens and phrase loops. Glitches and loops count
heavily against a story.

The order the stories are shown in means nothing. Do not prefer the
longer story for being longer. Answer "tie" only when you genuinely
cannot pick.

<target_voice>
{persona}
</target_voice>
"""


def load_persona(module: str | None = None) -> str:
    """The PERSONA text of a persona module (the target voice)."""
    return importlib.import_module(module or DEFAULT_PERSONA_MODULE).PERSONA


def load_persona_violations(module: str | None = None) -> tuple[str, ...]:
    mod = importlib.import_module(module or DEFAULT_PERSONA_MODULE)
    return tuple(getattr(mod, "PERSONA_VIOLATIONS", ()))


def score_system_prompt(persona: str) -> str:
    return _RUBRIC.format(persona=persona.strip())


def pairwise_system_prompt(persona: str) -> str:
    return _PAIRWISE.format(persona=persona.strip())


def score_user_prompt(*, prompt: str, form: str | None, story: str) -> str:
    form_line = f"Requested form: {form}\n" if form else ""
    return (
        f"Stimulus: {prompt}\n{form_line}\n"
        f"<story>\n{story}\n</story>\n\n"
        "Score this story against the rubric."
    )


def pairwise_user_prompt(*, prompt: str, form: str | None, first: str, second: str) -> str:
    form_line = f"Requested form: {form}\n" if form else ""
    return (
        f"Stimulus: {prompt}\n{form_line}\n"
        f"<story_1>\n{first}\n</story_1>\n\n"
        f"<story_2>\n{second}\n</story_2>\n\n"
        "Which story is better overall?"
    )


SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "modes": {
            "type": "array",
            "items": {"type": "string", "enum": list(COMEDIC_MODES)},
        },
        "primary_mode": {"type": "string", "enum": [*COMEDIC_MODES, "none"]},
        "lead_sense": {"type": "string", "enum": list(LEAD_SENSES)},
        "sense_order_fits": {"type": "boolean"},
        "glitches": {"type": "array", "items": {"type": "string"}},
        "repetition": {"type": "string", "enum": list(REPETITION_LEVELS)},
        "winks": {"type": "boolean"},
        "wink_quote": {"type": "string"},
        "voice": {"type": "integer"},
        "humor": {"type": "integer"},
        "coherence": {"type": "integer"},
        "on_prompt": {"type": "boolean"},
        "overall": {"type": "integer"},
        "rationale": {"type": "string"},
    },
    "required": [
        "modes", "primary_mode", "lead_sense", "sense_order_fits", "glitches",
        "repetition", "winks", "wink_quote", "voice", "humor", "coherence",
        "on_prompt", "overall", "rationale",
    ],
    "additionalProperties": False,
}

PAIRWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["1", "2", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["winner", "reason"],
    "additionalProperties": False,
}


def normalize_score(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a judge verdict and clamp numbers into range.

    Structured outputs guarantee the shape; numeric ranges are enforced
    here rather than in the schema so the schema stays within what the
    API accepts. Applies the overall caps from the rubric too, so a
    lenient verdict cannot slip past them.
    """
    out = dict(raw)
    for f in SCALE_FIELDS:
        out[f] = max(1, min(5, int(out[f])))
    overall = max(1, min(10, int(out["overall"])))
    if out["glitches"]:
        overall = min(overall, 5)
    if out["repetition"] == "severe_loop":
        overall = min(overall, 3)
    out["overall"] = overall
    # Keep modes unique, in rubric order, and consistent with primary_mode.
    modes = [m for m in COMEDIC_MODES if m in set(out["modes"])]
    if out["primary_mode"] != "none" and out["primary_mode"] not in modes:
        modes = [m for m in COMEDIC_MODES if m in {*modes, out["primary_mode"]}]
    out["modes"] = modes
    if not out["winks"]:
        out["wink_quote"] = ""
    return out
