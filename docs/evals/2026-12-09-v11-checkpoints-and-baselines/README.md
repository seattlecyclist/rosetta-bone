# Eval: v11 checkpoints against prompted baselines (2026-12-09)

The first judged evaluation of Rosetta Bone. It scores the v11 adapter at four saved checkpoints against three prompted baselines. Everything needed to compare a later run with these numbers is in this folder: the raw stories, every judge verdict, and the reports. The narrative and conclusions are in the matching entry at the end of [`docs/pilot-history.md`](../../pilot-history.md).

Run on 2026-12-08 PT (2026-12-09 UTC) on Mike's M2 Max, from `main` between `8416534` (judge, #11) and `8db927c` (#19, which recorded these results).

## Results

The judge's overall score is out of 10. Each system has 50 stories.

| System | Overall | ±95% | Voice | Humor | Coherence | Glitch | Loop | Modes/story | Wink |
|---|---|---|---|---|---|---|---|---|---|
| Opus 5.5 + persona | 9.04 | 0.08 | 4.96 | 4.42 | 5.00 | 0% | 0% | 3.70 | 4% |
| Sonnet 5.5 + persona | 8.70 | 0.15 | 4.94 | 4.14 | 4.94 | 0% | 0% | 3.66 | 6% |
| v11 iter 1,000 | 5.20 | 0.31 | 3.68 | 2.54 | 3.02 | 24% | 30% | 2.34 | 4% |
| Llama 3.1 8B + persona | 4.92 | 0.20 | 3.64 | 2.24 | 3.38 | 4% | 18% | 1.80 | 6% |
| v11 iter 600 | 4.84 | 0.23 | 3.60 | 2.40 | 2.92 | 18% | 54% | 2.10 | 0% |
| v11 iter 200 | 4.72 | 0.24 | 3.48 | 2.36 | 2.82 | 12% | 48% | 2.04 | 4% |
| v11 iter 2,000 (shipped) | 4.40 | 0.31 | 3.46 | 2.52 | 2.68 | 58% | 44% | 2.52 | 2% |

- **Voice, humor and coherence** are each scored 1 to 5.
- **Glitch** is the share of stories where the judge found glitch text. Any glitch caps the overall score at 5.
- **Loop** is the share of stories with a mild or severe repetition loop. A severe loop caps the overall score at 3.
- Per-mode shares and the script-based glitch check are in `judge/scores-c1e6b0dd4e.md`.

Overall score by prompt category:

| System | Trained prompts | Novel prompts |
|---|---|---|
| Opus 5.5 + persona | 9.08 | 9.00 |
| Sonnet 5.5 + persona | 8.60 | 8.80 |
| v11 iter 1,000 | 5.52 | 4.88 |
| Llama 3.1 8B + persona | 4.92 | 4.92 |
| v11 iter 600 | 5.04 | 4.64 |
| v11 iter 200 | 4.76 | 4.68 |
| v11 iter 2,000 | 4.68 | 4.12 |

**Blind pairs:** v11 iter 1,000 against Llama 3.1 8B + persona, 50 matched pairs, each judged in both orders. iter 1,000 won 30, lost 15 and tied 5, a win rate of 65% with ties counted as half. Report: `judge/pairs-4add20132e.json`.

**Prompt fix (#13):** the same checkpoints scored with the old inference instruction, "Write a {form} entry from a dog's first-person sensory point of view about the following stimulus: ...":

| Checkpoint | Old instruction | New instruction |
|---|---|---|
| iter 200 | 4.36 | 4.72 |
| iter 600 | 4.54 | 4.84 |

## Systems

| Label | What it is | Exact identity |
|---|---|---|
| `it200`, `it600`, `it1000`, `it2000` | v11 LoRA adapter at that training iteration | Run `data/adapters/llama31-8b-storyteller-v1/20260516T195645Z`, files `0000200_adapters.safetensors` and so on. sha256 prefixes: 200 `f9b30eb5ae3527c4`, 600 `9aee5bf68733cfa0`, 1,000 `abb61c03cdca25a7`, 2,000 `f95f4cd4141f5e7a` (the same file as the shipped `adapters.safetensors`). Trained on 314 stories, train_sha1 `1f0b57379c7cb5814d8e51061a850a4cd13ea067`. That corpus is lost. LoRA rank 8, scale 20, all 7 linear layers, top 8 layers. |
| `llama-prompted` | Base model, no adapter, persona as the system prompt | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, snapshot `241a666dad6cb93c8ff213d39a7f34a36bf26db4` |
| `sonnet-prompted` | Claude, persona as the system prompt | `claude-sonnet-5-5`, API defaults (temperature 1.0), `max_tokens` 8192 |
| `opus-prompted` | Claude, persona as the system prompt | `claude-opus-5-5`, API defaults (temperature 1.0), `max_tokens` 8192 |

The local systems (the four checkpoints and `llama-prompted`) use the 4-bit base above. They were sampled with mlx-lm 0.31.3 using the `[infer]` settings in `config/default.toml`: temperature 0.85, top_p 0.95, repetition penalty 1.05 and at most 600 tokens. The Claude systems used anthropic SDK 0.100.0.

**Persona:** `PERSONA` in `src/rosetta_bone/storyteller/sft/persona.py`. It was last changed in `1fcff47`, and the file's sha256 prefix is `5a6af5da93ad01e2`. The baselines got the persona text and nothing else: no retrieved passages, no comedic angle, no contract.

**Instruction:** each story was written from `format_instruction(stimulus, form)` as of `7291e83` (#13), for example "Write a vignette from a dog's point of view about the moon." Each row of the newer story files records the exact instruction in an `instruction` field. The `it1000`, `it2000` and `llama-prompted` files were written before that field existed. Timing shows they used the same template: they started after `7291e83` was pulled at 20:46 PT.

**Prompts:** the 10 entries in `config/eval_prompts.yaml` (sha256 prefix `c38c9cf4088e9fce`): 5 trained and 5 novel, 5 samples each, giving 50 stories per system. Generator: `scripts/generate_samples.py`.

## Judge

- Command: `rosetta-storyteller judge score` and `judge compare`, from #11 (`8416534`).
- Model: `claude-opus-5-5`, effort `medium`, 1 verdict per story, rubric version `2026-12-09.1`.
- Persona the judge scores against: `rosetta_bone.storyteller.sft.persona`.
- Repeat stability, measured on an earlier 20-story test: repeat verdicts on the same story differed by 0.4 points on average.
- Caveat: the judge is a Claude model, so it may prefer Claude-written stories. Sonnet scoring close to Opus suggests this is not the main effect.

## Cost

About $35 at list price in total:
- **Judge:** roughly 790 calls, about $30. This includes the superseded runs and the old-prompt arms.
- **Story generation with Sonnet and Opus:** a few dollars, across three rounds.
- **Local generation:** free, on the Mac. About 9 minutes per 50 stories.

## Superseded runs, kept for reference

- `stories/superseded-old-prompt/`: iter 200, iter 600, Sonnet and Opus written with the pre-#13 instruction. Their scores are in `judge/scores-f96bfa4ee9.*` under the `-oldprompt` labels. Those runs also recorded the truncated Claude scores.
- `stories/superseded-truncated/`: Sonnet and Opus with `max_tokens` 1,200. Their thinking used up the budget, so about 40% of stories stop mid-sentence, and the judge scored the cut-offs as glitches. Opus scored 7.72 here, against 9.04 when regenerated. Any Claude generator needs a large `max_tokens`.

## Files

- `stories/*.jsonl`: one row per story, with `prompt`, `form`, `category`, `sample`, `instruction` (where recorded) and `story`.
- `judge/scores-c1e6b0dd4e.json` and `.md`: the final scores, one record per story with the judge's rationale.
- `judge/scores-f96bfa4ee9.json` and `.md`: the old-prompt arms.
- `judge/pairs-4add20132e.json`: the blind pairs.
- `judge/verdicts.jsonl`: the judge's verdict cache. Copy it to `data/judge/verdicts.jsonl` to re-run these reports for free.

The originals are also on the Mac under `data/sweeps/v11-2026-12-09/` and `data/judge/`. `data/` is not tracked by git.
