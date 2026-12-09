# ruff: noqa: B008  (typer.Option in defaults is the standard Typer pattern)
"""`rosetta-storyteller judge ...` commands.

Registered on the main app with a single add_typer line in
storyteller/cli.py. Imports stay inside command bodies so `--help`
stays fast.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import typer

from rosetta_bone.common.config import load_config

judge_app = typer.Typer(
    help="Score generated stories with an LLM judge, and compare systems in blind pairs.",
    no_args_is_help=True,
)

_INPUTS_HELP = (
    "Story files: eval-<sha>.json from `eval`, a JSON list, or JSONL with "
    "prompt + story per row. Prefix with LABEL= to name the system "
    "(v11-it200=path). Repeat a label to merge files into one system."
)


_BATCH_HELP = (
    "Send the calls as one Message Batch: half price, same requests and "
    "verdicts, usually done in minutes (up to 24 h). --no-batch calls one by "
    "one for results in seconds. An interrupted batch run resumes on re-run "
    "without paying again."
)


def _make_judge(*, model: str, effort: str, cache: Path, persona_module: str | None,
                dry_run: bool, poll_interval: float = 30.0):
    from rosetta_bone.storyteller.judge.judge import Judge
    from rosetta_bone.storyteller.judge.rubric import load_persona

    client = None
    if not dry_run:
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv()
        client = Anthropic()
    return Judge(client, persona=load_persona(persona_module), cache_path=cache,
                 model=model, effort=effort, poll_interval=poll_interval)


def _run_id(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]


def _print_dry_run(judge, calls: int, batch: bool) -> None:
    from rosetta_bone.storyteller.judge.judge import estimate_cost

    cost = estimate_cost(judge.model, calls, batch=batch)
    how = "as a batch" if batch else "one by one"
    est = f", roughly ${cost:.2f} {how}" if cost is not None else ""
    typer.echo(f"Dry run: {calls} judge call(s) needed with {judge.model} "
               f"(effort {judge.effort}){est}. Cached verdicts are free.")


def _finish(judge) -> None:
    u = judge.usage
    if u.calls:
        typer.echo(f"\n{u.calls} API call(s): {u.input_tokens:,} uncached input, "
                   f"{u.cache_read_tokens:,} cache read, {u.cache_write_tokens:,} cache write, "
                   f"{u.output_tokens:,} output tokens. Cost about ${u.cost_usd:.2f}.")
    if u.batches:
        typer.echo("Batch(es): " + ", ".join(u.batches))
    if u.failures:
        typer.echo(f"{len(u.failures)} call(s) failed and were skipped:", err=True)
        for f in u.failures[:20]:
            typer.echo(f"  {f}", err=True)
        typer.echo("Re-run the same command to retry only the failed ones.", err=True)


@judge_app.command("score")
def score_cmd(
    inputs: list[str] = typer.Argument(..., help=_INPUTS_HELP),
    repeats: int = typer.Option(
        1, "--repeats",
        help="Judge each story this many times. Scores are averaged and the "
             "report shows how far repeats disagree (a stability check).",
    ),
    model: str = typer.Option("claude-opus-5-5", "--model", help="Judge model."),
    effort: str = typer.Option("medium", "--effort", help="low | medium | high"),
    workers: int = typer.Option(4, "--workers", help="Parallel API calls (with --no-batch)."),
    batch: bool = typer.Option(True, "--batch/--no-batch", help=_BATCH_HELP),
    poll_interval: float = typer.Option(30.0, "--poll-interval",
                                        help="Seconds between batch status checks."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count calls and cost; call nothing."),
    out_dir: Path | None = typer.Option(
        None, "--out", help="Where to write the report. Default: <data_dir>/judge/."),
    cache: Path | None = typer.Option(
        None, "--cache", help="Verdict cache. Default: <data_dir>/judge/verdicts.jsonl."),
    persona_module: str | None = typer.Option(
        None, "--persona-module",
        help="Persona whose voice the judge scores against. Default: [persona] in --config."),
    config_path: Path = typer.Option(Path("config/default.toml"), "--config"),
) -> None:
    """Score every story on the rubric and print a per-system table."""
    from rosetta_bone.storyteller.judge.inputs import load_stories
    from rosetta_bone.storyteller.judge.report import format_scores, per_story, summarize_by_system
    from rosetta_bone.storyteller.judge.rubric import RUBRIC_VERSION, load_persona_violations

    cfg = load_config(config_path)
    persona_module = persona_module or cfg.persona.module
    judge_dir = cfg.paths.data_dir / "judge"
    out_dir = out_dir or judge_dir
    judge = _make_judge(model=model, effort=effort, cache=cache or judge_dir / "verdicts.jsonl",
                        persona_module=persona_module, dry_run=dry_run,
                        poll_interval=poll_interval)

    stories = load_stories(inputs)
    systems = sorted({s.system for s in stories})
    typer.echo(f"Loaded {len(stories)} stories from {len(systems)} system(s): "
               + ", ".join(systems))
    pending = judge.pending_scores(stories, repeats)
    if dry_run:
        _print_dry_run(judge, pending, batch)
        return

    judge.score_all(stories, repeats=repeats, workers=workers, batch=batch)
    rows = per_story(judge, stories, repeats, load_persona_violations(persona_module))
    summary = summarize_by_system(rows)

    rid = _run_id(RUBRIC_VERSION, model, effort, repeats,
                  sorted((s.system, s.sha) for s in stories))
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "scores", "rubric_version": RUBRIC_VERSION, "judge_model": model,
        "effort": effort, "repeats": repeats, "persona_module": persona_module,
        "inputs": inputs, "summary": summary, "stories": rows,
    }
    json_path = out_dir / f"scores-{rid}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    table = format_scores(summary)
    (out_dir / f"scores-{rid}.md").write_text(
        f"# Judge scores\n\nRubric {RUBRIC_VERSION}, judge {model} (effort {effort}), "
        f"{repeats} verdict(s) per story.\n\n{table}\n")
    typer.echo("\n" + table)
    typer.echo(f"\nReport: {json_path} (and .md)")
    _finish(judge)


@judge_app.command("compare")
def compare_cmd(
    a: str = typer.Argument(..., help="System A: path or LABEL=path. " + _INPUTS_HELP),
    b: str = typer.Argument(..., help="System B: path or LABEL=path."),
    one_order: bool = typer.Option(
        False, "--one-order",
        help="Judge each pair once in a random blind order instead of both "
             "orders. Half the cost; position bias is not cancelled.",
    ),
    model: str = typer.Option("claude-opus-5-5", "--model", help="Judge model."),
    effort: str = typer.Option("medium", "--effort", help="low | medium | high"),
    workers: int = typer.Option(4, "--workers", help="Parallel API calls (with --no-batch)."),
    batch: bool = typer.Option(True, "--batch/--no-batch", help=_BATCH_HELP),
    poll_interval: float = typer.Option(30.0, "--poll-interval",
                                        help="Seconds between batch status checks."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count calls and cost; call nothing."),
    out_dir: Path | None = typer.Option(None, "--out"),
    cache: Path | None = typer.Option(None, "--cache"),
    persona_module: str | None = typer.Option(None, "--persona-module"),
    config_path: Path = typer.Option(Path("config/default.toml"), "--config"),
) -> None:
    """Blind pairwise comparison of two systems, matched by prompt and sample."""
    from rosetta_bone.storyteller.judge.inputs import load_stories
    from rosetta_bone.storyteller.judge.judge import build_pairs
    from rosetta_bone.storyteller.judge.report import format_pairs, summarize_pairs
    from rosetta_bone.storyteller.judge.rubric import RUBRIC_VERSION

    cfg = load_config(config_path)
    persona_module = persona_module or cfg.persona.module
    judge_dir = cfg.paths.data_dir / "judge"
    out_dir = out_dir or judge_dir
    judge = _make_judge(model=model, effort=effort, cache=cache or judge_dir / "verdicts.jsonl",
                        persona_module=persona_module, dry_run=dry_run,
                        poll_interval=poll_interval)

    stories_a = load_stories([a])
    stories_b = load_stories([b])
    sys_a, sys_b = stories_a[0].system, stories_b[0].system
    if sys_a == sys_b:
        raise typer.BadParameter(f"Both sides are labelled {sys_a!r}; name them with LABEL=path.")
    pairs = build_pairs(stories_a + stories_b, sys_a, sys_b)
    if not pairs:
        typer.echo("No (prompt, sample) appears in both inputs; nothing to compare.", err=True)
        raise typer.Exit(2)
    both = not one_order
    typer.echo(f"{len(pairs)} matched pairs: {sys_a} vs {sys_b}.")
    if dry_run:
        _print_dry_run(judge, judge.pending_pairs(pairs, both), batch)
        return

    judge.compare_all(pairs, both_orders=both, workers=workers, batch=batch)
    summary = summarize_pairs(judge, pairs, both)
    rid = _run_id(RUBRIC_VERSION, model, effort, both,
                  sorted((p.a.sha, p.b.sha) for p in pairs), sys_a, sys_b)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"pairs-{rid}.json"
    path.write_text(json.dumps({
        "kind": "pairs", "rubric_version": RUBRIC_VERSION, "judge_model": model,
        "effort": effort, "inputs": [a, b], "summary": summary,
    }, indent=2, ensure_ascii=False))
    typer.echo("\n" + format_pairs(summary))
    typer.echo(f"\nReport: {path}")
    _finish(judge)
