"""LLM judge: scores generated stories on a fixed rubric and runs blind pairs.

Entry point is the `rosetta-storyteller judge` command group (judge/cli.py).
The pieces:

- rubric.py      what the judge is asked, and the JSON schemas it must answer in
- heuristics.py  free, deterministic checks (glitch tokens, phrase loops)
- inputs.py      loads stories from eval-<sha>.json files or plain JSONL
- judge.py       calls Claude, caches every verdict on disk
- report.py      turns cached verdicts into per-system tables and win rates
"""
