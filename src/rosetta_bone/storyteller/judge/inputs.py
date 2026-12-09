"""Load stories to judge.

Accepted files, auto-detected:

1. An `eval-<sha>.json` written by `rosetta-storyteller eval`: an object
   with a `results` list. The system label defaults to the adapter
   directory name.
2. A JSON list of story objects.
3. JSONL, one story object per line.

A story object needs `prompt` and `story` (`text` or `output` also work
for the story). Optional: `form`, `category` (trained / novel), and
`sample` (0, 1, 2... when there are several samples per prompt). When
`sample` is missing, samples are numbered in file order per prompt.

Name a system explicitly with `label=path`. Passing the same label twice
merges the files, so five single-sample eval runs can form one system.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_STORY_KEYS = ("story", "text", "output")


@dataclass(frozen=True)
class Story:
    system: str
    prompt: str
    story: str
    sample: int
    form: str | None = None
    category: str | None = None
    source: str | None = None

    @property
    def sha(self) -> str:
        """Content hash of what the judge sees. Labels are not included,
        so the same story judged under two names hits the same cache."""
        body = json.dumps([self.prompt, self.form, self.story], ensure_ascii=False)
        return hashlib.sha1(body.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sha": self.sha}


def parse_spec(spec: str) -> tuple[str | None, Path]:
    """Split `label=path` into its parts; a bare path has no label."""
    if "=" in spec:
        label, _, path = spec.partition("=")
        if label and path and "/" not in label:
            return label, Path(path)
    return None, Path(spec)


def _rows_and_default_label(path: Path) -> tuple[list[dict[str, Any]], str]:
    text = path.read_text()
    stripped = text.lstrip()
    if stripped.startswith("{") and '"results"' in text:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            adapter = payload.get("adapter_dir")
            label = Path(adapter).name if adapter else path.stem
            return payload["results"], label
    if stripped.startswith("["):
        return json.loads(text), path.stem
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows, path.stem


def _story_text(row: dict[str, Any], path: Path, i: int) -> str:
    for k in _STORY_KEYS:
        if isinstance(row.get(k), str):
            return row[k]
    raise ValueError(f"{path}: row {i} has none of {_STORY_KEYS}")


def load_stories(specs: list[str]) -> list[Story]:
    """Load every story from `specs` (each `path` or `label=path`)."""
    stories: list[Story] = []
    next_sample: dict[tuple[str, str], int] = {}
    for spec in specs:
        label, path = parse_spec(spec)
        if not path.exists():
            raise FileNotFoundError(path)
        rows, default_label = _rows_and_default_label(path)
        system = label or default_label
        for i, row in enumerate(rows):
            if "prompt" not in row:
                raise ValueError(f"{path}: row {i} has no 'prompt'")
            key = (system, row["prompt"])
            if isinstance(row.get("sample"), int):
                sample = row["sample"]
                next_sample[key] = max(next_sample.get(key, 0), sample + 1)
            else:
                sample = next_sample.get(key, 0)
                next_sample[key] = sample + 1
            stories.append(Story(
                system=system,
                prompt=row["prompt"],
                story=_story_text(row, path, i),
                sample=sample,
                form=row.get("form"),
                category=row.get("category"),
                source=str(path),
            ))
    return stories
