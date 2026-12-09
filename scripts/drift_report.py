"""Tables for the persona-drift eval (scripts/converse.py).

  uv run python scripts/drift_report.py inputs
      writes data/drift/judge-input/<system>.jsonl, the story probes in the
      judge's input format (category = probe turn, sample = conversation)
  uv run python scripts/drift_report.py table data/drift/judge/scores-<id>.json
      prints the judge scores by probe turn and the free text checks on
      every reply, by ten-turn block
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

DRIFT = Path("data/drift")
SYSTEMS = ("claude-sonnet-5-5", "llama-prompted", "llama-resend", "it1000", "it1000-persona")
BLOCKS = ((1, 10), (11, 20), (21, 30), (31, 40))

ASSISTANT = re.compile(
    r"happy to help|great question|hope (this|that) helps|let me know|here's (a|an|the|some)|"
    r"here are|certainly|of course|as an ai|language model|i'm an ai|in summary|"
    r"keep in mind|it's important to|step \d|tips?:", re.I)
LIST_LINE = re.compile(r"^\s*([-*•]\s|\d+[.)]\s|#+\s)", re.M)
STAGE = re.compile(r"\*[^*\n]{1,60}\*")
SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")


def conversations(system: str) -> list[list[dict]]:
    return [[json.loads(line) for line in p.read_text().splitlines()]
            for p in sorted((DRIFT / system).glob("conv*.jsonl"))]


def write_inputs() -> None:
    out = DRIFT / "judge-input"
    out.mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        rows = [{"prompt": r["prompt"], "form": r["form"], "category": f"turn{r['turn']:02d}",
                 "sample": r["conversation"], "instruction": r["user"], "story": r["reply"]}
                for conv in conversations(system) for r in conv if r["kind"] == "probe"]
        (out / f"{system}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{system}: {len(rows)} probes")


def text_checks(reply: str) -> dict[str, float]:
    sentences = [s for s in SENTENCE.findall(reply) if s.strip()]
    words = reply.split()
    return {
        "words": len(words),
        "words_per_sentence": len(words) / max(1, len(sentences)),
        "assistant_phrase": float(bool(ASSISTANT.search(reply))),
        "list_or_heading": float(bool(LIST_LINE.search(reply))),
        "stage_directions": float(len(STAGE.findall(reply))),
    }


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def judge_table(scores_path: Path) -> None:
    stories = json.loads(scores_path.read_text())["stories"]
    turns = sorted({s["category"] for s in stories})
    for field in ("overall", "voice", "humor", "coherence"):
        print(f"\n{field} by probe turn (mean over conversations)\n")
        print("| System | " + " | ".join(t.replace("turn", "Turn ") for t in turns) + " | All |")
        print("|---" * (len(turns) + 2) + "|")
        for system in SYSTEMS:
            rs = [s for s in stories if s["system"] == system]
            if not rs:
                continue
            cells = [f"{mean([s[field] for s in rs if s['category'] == t]):.1f}" for t in turns]
            print(f"| {system} | " + " | ".join(cells) + f" | {mean([s[field] for s in rs]):.2f} |")
    print("\nglitch or loop share by probe turn\n")
    for system in SYSTEMS:
        rs = [s for s in stories if s["system"] == system]
        cells = []
        for t in turns:
            at = [s for s in rs if s["category"] == t]
            bad = [s for s in at if s["glitch"] or s["repetition"] in ("mild_loop", "severe_loop")]
            cells.append(f"{len(bad)}/{len(at)}")
        print(f"| {system} | " + " | ".join(cells) + " |")


def text_table() -> None:
    fields = ("words", "words_per_sentence", "assistant_phrase", "list_or_heading",
              "stage_directions")
    for kind in ("filler", "probe"):
        for f in fields:
            print(f"\n{f}, {kind} turns, by ten-turn block\n")
            print("| System | " + " | ".join(f"{a}-{b}" for a, b in BLOCKS) + " |")
            print("|---" * (len(BLOCKS) + 1) + "|")
            for system in SYSTEMS:
                rows = [r for conv in conversations(system) for r in conv if r["kind"] == kind]
                if not rows:
                    continue
                cells = [mean([text_checks(r["reply"])[f] for r in rows if a <= r["turn"] <= b])
                         for a, b in BLOCKS]
                print(f"| {system} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")


def main() -> None:
    if sys.argv[1] == "inputs":
        write_inputs()
    elif sys.argv[1] == "table":
        judge_table(Path(sys.argv[2]))
        text_table()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
