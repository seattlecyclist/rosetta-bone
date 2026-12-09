# The story judge

`rosetta-storyteller judge` scores generated stories with a current
Claude model, so pilots can be compared on numbers instead of a reading
of a few samples. It answers two questions:

- **`judge score`**: how good is each system on an absolute rubric?
- **`judge compare`**: given two systems, which one wins in blind pairs?

A "system" is any source of stories: an adapter, one checkpoint of an
adapter, plain Llama with the persona as a prompt, or a frontier model
with the persona. The judge only reads text files, so it does not care
how the stories were made.

## Quick start

```bash
# Credentials: ant auth login   # or set ANTHROPIC_API_KEY (.env works)

# 1. See what it would cost. Calls nothing.
uv run rosetta-storyteller judge score \
  v11=data/adapters/llama31-8b-storyteller-v1/20260516T195645Z/eval-<sha>.json \
  --dry-run

# 2. Score. Prints a table and writes data/judge/scores-<id>.json and .md
uv run rosetta-storyteller judge score \
  it200=samples/v11-it200.jsonl \
  it2000=samples/v11-it2000.jsonl \
  llama-prompted=samples/llama-persona.jsonl

# 3. Blind pairwise: does iteration 200 beat iteration 2000?
uv run rosetta-storyteller judge compare \
  it200=samples/v11-it200.jsonl it2000=samples/v11-it2000.jsonl
```

Re-running a command is free: every verdict is cached in
`data/judge/verdicts.jsonl`, keyed by the story text, the rubric
version, the judge model and the effort level. If some calls fail, run
the same command again and only the missing ones are retried.

## Input files

Three formats, detected automatically:

1. An `eval-<sha>.json` from `rosetta-storyteller eval`. The system is
   labelled with the adapter directory name unless you give a label.
2. A JSON list of story objects.
3. JSONL, one story object per line.

A story object is:

```json
{"prompt": "the mailman arriving", "story": "...", "form": "diary",
 "category": "trained", "sample": 0}
```

Only `prompt` and `story` are required (`text` or `output` are accepted
for the story). `category` (`trained` / `novel`, as in
`config/eval_prompts.yaml`) splits the report. `sample` numbers several
samples of one prompt; when missing, samples are numbered in file order.

Prefix a path with `label=` to name the system. Repeating a label merges
files, so five single-sample eval runs can be one system:
`it200=run1.json it200=run2.json ...`.

**Five samples per prompt is the intended setup.** At temperature 0.85
one sample per prompt is too noisy to rank systems. `eval` writes one
sample per prompt, so for now write the samples as JSONL from a short
script that calls `rosetta_bone.storyteller.infer.generate.generate`
five times per prompt with `adapter_override=` set to the checkpoint's
adapter directory.

## What is measured

Per story, the judge returns (schema in `judge/rubric.py`):

| Field | Meaning |
|---|---|
| `modes`, `primary_mode` | Which of the five comedic modes in `docs/comedic-modes.md` appear |
| `lead_sense`, `sense_order_fits` | Which sense leads, and whether that follows the persona's sound-at-distance / smell-up-close rule |
| `glitches` | Verbatim glitch text: foreign script, code identifiers, template tokens |
| `repetition` | none, comic (on purpose), mild_loop, severe_loop |
| `winks` | The dog shows it knows it is funny (the persona says that is broken) |
| `voice`, `humor`, `coherence` | 1 to 5, anchored in the rubric |
| `overall` | 1 to 10; any glitch caps it at 5, a severe loop at 3 |

Alongside, free deterministic checks run on every story
(`judge/heuristics.py`): non-Latin script and code-identifier detection,
the share of repeated 4-word phrases, the most repeated sentence, and the
persona module's own violation list. The report shows the judge's
glitch rate next to the script's, so a judge that misses glitches is
visible.

The report has one row per system: mean overall with a 95% interval,
the three scales, glitch, loop and wink rates, comedic modes per story,
how often each mode appears, and lead-sense counts. With more than one
`category`, it also splits trained vs novel prompts.

## Blind pairs

`judge compare A B` matches stories by `(prompt, sample)` and asks the
judge which of two unlabelled stories is better. By default each pair
is judged twice, once in each order: a system wins the pair only if it
wins one order and at least ties the other. A split is position bias
and counts as a tie. `--one-order` halves the cost with one random
(but reproducible) order per pair.

## Checking the judge itself

The roadmap's done-criteria for the judge are that it is stable and that
it ranks a known-bad adapter below v11. To check both:

```bash
# Stability: judge every story three times. The report adds the mean
# gap between repeat verdicts on the same story (overall, 1 to 10).
uv run rosetta-storyteller judge score v11=... --repeats 3

# Sanity: an early pilot adapter should come out clearly below v11.
uv run rosetta-storyteller judge score early=... v11=...
```

## Options worth knowing

- `--model` (default `claude-opus-5-5`) and `--effort` (default
  `medium`). Both are part of the cache key: verdicts from different
  judges are never mixed. Keep one judge for a whole comparison.
- `--persona-module` scores against another voice, for example
  `rosetta_bone.storyteller.sft.persona_kids` for the kids adapter.
  It defaults to `[persona]` in `--config`, so
  `--config config/default-kids.toml` does the same.
- `--batch` (default) or `--no-batch`: see Cost below.
- `--workers` (default 4) sets parallel API calls with `--no-batch`.
- Bump `RUBRIC_VERSION` in `judge/rubric.py` whenever the rubric text
  or schema changes, so old verdicts are not reused.

## Cost

By default every command sends its calls as one **Message Batch**,
which is half price. The requests are the same as one-by-one calls
(same model, effort, prompts and schema), and the verdicts land in the
same cache under the same keys, so batch and direct verdicts mix freely
and scores stay comparable with earlier runs. A batch usually finishes
in a few minutes and can take up to 24 hours. Use `--no-batch` when you
want results in seconds, for example a quick check of a few stories.

Each submitted batch is written to `data/judge/batches.jsonl` before the
command waits on it. If you stop the command (Ctrl-C, a closed laptop),
run it again: it collects the earlier batch instead of paying for the
calls a second time.

Every verdict row in the cache records the tokens the call used
(`usage`) and whether it was a batch call (`batch`). At the end of a run
the command prints the tokens and the dollar cost at list price.

`--dry-run` prints an estimate from token counts measured on
2026-12-09 (Opus 5.5, effort medium): about 4,400 cached system-prompt
tokens, 600 story tokens and 320 to 440 output tokens per score call.
That is about $0.012 per call one by one and $0.006 in a batch. Scoring
10 prompts x 5 samples for one system is about $0.30 in a batch; a
both-orders comparison of two systems (100 calls, two stories each) is
about $0.70. The rubric and persona are a cached system prompt, read
at 5% of the input price. With `--no-batch`, the first call runs alone
so the parallel calls after it read that cache instead of each writing
it.

Prices live in `src/rosetta_bone/storyteller/sft/cost.py`, checked
against https://platform.claude.com/docs/en/about-claude/pricing.
