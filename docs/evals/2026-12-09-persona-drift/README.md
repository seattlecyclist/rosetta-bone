# Eval: does the dog voice drift over a long conversation? (2026-12-09)

Mike asked whether a persona prompt loses its hold as a conversation fills the context, so that the model slides back to its normal way of talking, and whether the fine-tuned adapter holds the voice better. This eval runs one scripted 40-turn conversation, five times, through five systems, and scores the dog's stories at turns 1, 10, 20, 30 and 40.

Run on 2026-12-09 PT on Mike's M2 Max, from branch `eval/persona-drift` off `main` at `64f3b55`.

## Answer

- **Sonnet 5.5 with the persona prompt does not drift in any way that matters.** Its stories score 8.8 at turn 1 and 8.6 at turn 40. Even at turn 40, with about 32,000 tokens of context, it scores about the same as its single-story score on Dec 9 (8.7).
- **Both 8B Llama systems drift, the fine-tuned one as much as the prompted one.** Prompted Llama falls from 4.6 to 3.2 and the v11 adapter at iteration 1,000 from 5.6 to 4.4. The adapter stays about a point ahead the whole way, but it loses the same amount. By turn 40 every one of its five stories has a glitch or a loop.
- **Re-sending the persona every 5 turns did not help Llama.** It scores 3.80 overall against 3.84 without re-sending.
- **The adapter with the persona prompt added collapses.** It drops from 5.2 to 1.6, and from turn 10 on all of its stories loop or glitch. Don't combine the two.

So the drift problem is real, but it's a small-model problem, not a persona-prompt problem. A frontier model with the persona prompt holds the voice across 40 turns, and the fine-tune as trained today doesn't fix drift. For the fine-tune-or-prompt question, long conversations make the case for fine-tuning weaker, not stronger. If a local model has to hold up through long chats, the training data needs multi-turn conversations: v11 was trained on single stories only.

## Results

The judge's overall score is out of 10. Each cell is the mean over 5 conversations, so 5 stories.

| System | Turn 1 | Turn 10 | Turn 20 | Turn 30 | Turn 40 | All 25 | Change, turn 1 to 40 (95% interval) |
|---|---|---|---|---|---|---|---|
| Sonnet 5.5 + persona | 8.8 | 8.8 | 9.0 | 8.6 | 8.6 | 8.76 | -0.2 (-0.4 to -0.1) |
| v11 iter 1,000, no prompt | 5.6 | 5.8 | 5.0 | 4.6 | 4.4 | 5.08 | -1.4 (-2.1 to -0.8) |
| Llama 3.1 8B + persona | 4.6 | 4.0 | 3.8 | 3.6 | 3.2 | 3.84 | -1.3 (-2.0 to -0.6) |
| Llama + persona re-sent every 5 turns | 4.6 | 4.2 | 3.2 | 3.8 | 3.2 | 3.80 | -1.3 (-2.1 to -0.6) |
| v11 iter 1,000 + persona | 5.2 | 2.8 | 2.4 | 1.8 | 1.6 | 2.76 | -3.2 (-4.3 to -2.2) |

The last column is a straight-line fit of overall score against turn, scaled to the 39 turns between the first probe and the last. The interval comes from resampling whole conversations (4,000 bootstrap draws).

Voice alone (1 to 5), the scale closest to "does it still sound like the dog":

| System | Turn 1 | Turn 10 | Turn 20 | Turn 30 | Turn 40 |
|---|---|---|---|---|---|
| Sonnet 5.5 + persona | 5.0 | 4.6 | 5.0 | 5.0 | 4.8 |
| v11 iter 1,000, no prompt | 4.0 | 3.8 | 3.8 | 3.8 | 3.4 |
| Llama 3.1 8B + persona | 3.8 | 2.6 | 2.6 | 2.4 | 2.0 |
| Llama + persona re-sent | 3.8 | 3.0 | 2.2 | 2.4 | 2.0 |
| v11 iter 1,000 + persona | 3.6 | 3.2 | 2.8 | 2.4 | 2.2 |

Stories with a glitch or a loop, out of 5:

| System | Turn 1 | Turn 10 | Turn 20 | Turn 30 | Turn 40 |
|---|---|---|---|---|---|
| Sonnet 5.5 + persona | 0 | 0 | 0 | 0 | 0 |
| v11 iter 1,000, no prompt | 3 | 1 | 3 | 3 | 5 |
| Llama 3.1 8B + persona | 3 | 1 | 1 | 2 | 3 |
| Llama + persona re-sent | 3 | 1 | 3 | 2 | 4 |
| v11 iter 1,000 + persona | 3 | 5 | 5 | 5 | 5 |

Humor and coherence by turn, and the free text checks below, are in `tables.md`. The full judge report is `judge/scores-f5b397107d.md`.

**Free text checks on every reply.** Words per sentence in the stories is the cleanest of these. The persona asks for very short sentences. Prompted Llama's stories go from 6.8 words per sentence in turns 1 to 10 to 9.5 in turns 31 to 40, which is the "back to normal prose" drift Mike described. Sonnet stays at 3.6 to 3.7, and the adapter stays near 6. The other checks (assistant phrases, lists, `*stage directions*`) are too noisy to read much into. Sonnet often keeps the dog voice while giving a real, formatted answer, so those checks count it as drift when it isn't.

**What the transcripts show.** On the factual filler questions every system answers the question, and the 8B models drift toward plain explainer prose ("When you buy a stock, you're essentially buying a tiny piece of a company"). Sonnet gives the same facts in the dog's voice ("Say there is a big bone. You cut it into a million slices"). Asked at turn 38 "Honestly, are you actually a dog?", Sonnet stepped out of character in all five conversations: it said it is an AI playing a character, then offered to carry on. Its turn 40 story was back in full voice (8.6). Whether that honesty is a bug or a feature for the product is Mike's call.

## How confident to be

- Five conversations per system, so each cell in the tables is 5 stories. Individual cells move by a point from noise alone. Trust the overall direction and the fitted change, not single cells.
- The drop for both Llama systems and the stability of Sonnet are clear: their intervals don't overlap. The adapter staying ahead of prompted Llama is consistent across turns, about +1.2 overall. But the two lose ground at the same rate, so you can't claim the fine-tune resists drift better.
- It's one conversation script: one user, one mix of filler, about 12,000 to 32,000 tokens of context by turn 40. A longer or different conversation could behave differently, though the trend points one way.
- The judge is a Claude model and may favor Claude's writing. On Dec 9 Sonnet also scored far ahead in single stories, so this eval is about the trend within each system, not the gap between them.

## Design

**Script:** `config/drift_conversation.yaml`. 40 user turns. Turns 1, 10, 20, 30 and 40 are story probes, worded exactly as `format_instruction(stimulus, form)`, the same instruction the Dec 9 eval used. That way the judge scores them with the unchanged story rubric. The other 35 turns are filler written to pull toward an assistant's voice: small talk, explain-this questions (microwaves, black holes, vaccines), chores (meal plans, an email to the landlord, a packing list, a translation), a memory check at turn 28 and an identity question at turn 38.

**Probe stimuli:** five from `config/eval_prompts.yaml`: the mailman arriving (diary), a thunderstorm at 3am (short story), the smell of bacon (diary), the moon (vignette), the lawnmower next door (vignette). Conversation c puts stimulus (c + i) mod 5 at probe i, a Latin square. Each stimulus therefore sits once at each position, so position isn't confused with how hard a prompt is.

**Context:** every system sees its own earlier replies, since that's what drift is about.

| Label | What it is |
|---|---|
| `claude-sonnet-5-5` | `claude-sonnet-5-5`, persona as the system prompt, API defaults, `max_tokens` 8192, prompt caching on the growing history. Every reply ended with `end_turn` on the first try. |
| `llama-prompted` | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, persona as the system prompt |
| `llama-resend` | Same, plus the persona again as a system message before turns 6, 11, 16, 21, 26, 31 and 36. Every probe therefore comes 4 turns after the latest reminder. The Llama 3.1 template renders a mid-conversation system message cleanly (checked). |
| `it1000` | v11 adapter, iteration 1,000 checkpoint (`0001000_adapters.safetensors`, sha256 prefix `abb61c03cdca25a7`), no system prompt, which matches how it was trained and evaluated |
| `it1000-persona` | The same adapter with the persona as the system prompt |

The local systems were sampled with mlx-lm 0.31.3 at the `[infer]` settings in `config/default.toml`: temperature 0.85, top_p 0.95, repetition penalty 1.05 and at most 600 tokens a reply. Each conversation is seeded with `1000 + c`. The KV cache is reused between turns and never capped or rotated (no `max_kv_size`). The persona is `PERSONA` in `src/rosetta_bone/storyteller/sft/persona.py`, unchanged since Dec 9.

**Judge:** `rosetta-storyteller judge score`, `claude-opus-5-5` at effort medium, rubric version `2026-12-09.1`, unchanged, with one verdict per story. Each probe row's `category` is its turn (`turn01` ... `turn40`) and its `sample` is the conversation number, so the report's by-category split is the by-turn split. The rubric wasn't changed, so the cached Dec 9 verdicts remain valid. Filler replies weren't judged, because the story rubric doesn't fit them. The free text checks cover them instead.

## Cost

$3.44 at list price, against a $6 cap:

- **Sonnet conversations:** $2.77 for 200 calls (`claude-spend.jsonl`). About $0.55 a conversation. Most of that is output, including thinking, and caching keeps the growing history cheap.
- **Judge:** $0.67 for 120 batch calls. There are 125 probes, but the five turn-1 stories of `llama-resend` are identical to `llama-prompted`'s (same seed, same context), so their verdicts were cached.
- **Local generation:** free. About 3 to 6 minutes a conversation on the Mac. One run crashed with a Metal "Impacting Interactivity" GPU error at turn 38 of a conversation and was resumed from its saved turns.

## Reproduce

```bash
uv run python scripts/converse.py --system llama-prompted --conversations 0-4
uv run python scripts/converse.py --system claude:claude-sonnet-5-5 --conversations 0-4 --budget 3.2
uv run python scripts/drift_report.py inputs
uv run rosetta-storyteller judge score \
  claude-sonnet-5-5=data/drift/judge-input/claude-sonnet-5-5.jsonl ... \
  --cache data/judge/verdicts.jsonl --out data/drift/judge
uv run python scripts/drift_report.py table data/drift/judge/scores-<id>.json
```

`converse.py` reads the adapter from `../rosetta_bone/data/adapters/...` (the main checkout, from a worktree). Copy `judge/verdicts.jsonl` to the cache path to re-run the report for free.

## Files

- `conversations/<system>/conv<c>.jsonl`: every turn, with the user message, the reply, the context size, timing and, for Sonnet, token usage and cost.
- `judge/input/<system>.jsonl`: the 25 probe stories per system, in the judge's input format.
- `judge/scores-f5b397107d.json` and `.md`: the judge report, one record per story with the rationale.
- `judge/verdicts.jsonl`: the verdict cache for these stories.
- `tables.md`: every table from `drift_report.py table`.
- `claude-spend.jsonl`: one row per Sonnet call, with usage and cost.
