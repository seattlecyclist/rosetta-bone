# Eval: do the three pillars matter? (2026-12-09)

Roadmap item rm-pillar-ablation. Two small training corpora were written by the same teacher from the same stimuli and angles. The only difference is whether the science, style and behavior passages were in the request. Both were scored by the judge. No model was trained.

The run was on 2026-12-09 at 8:47 AM PST on Mike's Mac, from branch `claude/pillar-ablation` (the `--no-retrieval` flag, commit `d8e6994`) on top of `main` at `da3b061`.

## Result

The pillars make no measurable difference to story quality.

| Corpus | Stories | Overall | ±95% | Voice | Humor | Coherence | Glitch | Modes/story | Wink | Sense fits |
|---|---|---|---|---|---|---|---|---|---|---|
| No pillars | 120 | 8.18 | 0.11 | 4.46 | 4.03 | 4.95 | 1% | 3.08 | 10% | 77% |
| With pillars | 118 | 8.08 | 0.14 | 4.42 | 3.98 | 4.91 | 3% | 2.98 | 6% | 79% |

- **Variety:** both corpora have the same story length, 405 and 402 words. The corpus without pillars has slightly more variety: 2,119 distinct words against 2,015, and a 0.669 share of distinct word trigrams against 0.655.
- **Teacher cost:** $0.62 without pillars against $0.88 with them, at batch prices with caching.
- **Comedic modes:** the share of stories showing each mode is in `judge/scores-79abb52fd9.md`.

## Setup

- **Teacher:** `claude-sonnet-4-6`, the same model as v9 to v11, via the Batches API, `max_tokens` 1500. Command: `rosetta-storyteller sft generate --count 120 --max-requests 120`, with `--no-retrieval` for one arm.
- **Requests:** the first 120 `(stimulus, angle, variation, form)` tuples from `config/stimuli.yaml`, covering 14 stimuli. Both arms got identical tuples.
- **Persona:** the current `PERSONA` in `src/rosetta_bone/storyteller/sft/persona.py`, the v11 persona, last changed in `1fcff47`.
- **With pillars:** the normal request, with the nearest science, style and behavior chunks from `data/embeddings` and the grounding contract.
- **No pillars:** the persona plus the same contract without the paragraph telling the teacher to ground in `<science>`, `<style>` and `<behavior>`. Same user turn: stimulus, angle, form and variation.
- **Merge:** `sft merge` from `main` with story-text dedup (#9) and canonical instructions (#13). It kept 118 of 120 with pillars (2 stories were invalid JSON) and 120 of 120 without.
- **Judge:** `rosetta-storyteller judge score`, `claude-opus-5-5`, effort `medium`, rubric `2026-12-09.1`, one verdict per story. 238 calls, about $9 at list price.

The judge scores voice, humor and coherence against the persona. It cannot see whether a science detail is accurate. So "no difference" means no difference in how the stories read, which is what the fine-tuned model learns.

## What it means

The ingest, chunk and embed stages do not earn their keep for this voice. The persona and the angle carry the stories. Candidate new pillars from the reassessment should feed angles, stimuli or the household events, not retrieval. Dropping retrieval from generation would also make the pipeline cheaper and simpler. That is a decision for Mike, not something this record changes.

## Files

- `stories/retrieval.jsonl`, `stories/no-retrieval.jsonl`: the merged stories as judge input, with `prompt` (the canonical instruction) and `story`.
- `stories/batch-*.jsonl`: the raw Batches API results, including usage.
- `judge/scores-79abb52fd9.json` and `.md`: per-story verdicts and the report.

The originals are on the Mac under `data/sft-ablation-retrieval/`, `data/sft-ablation-no-retrieval/` and `data/sweeps/pillar-ablation-2026-12-09/`.
