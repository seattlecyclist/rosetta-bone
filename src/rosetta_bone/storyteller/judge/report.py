"""Aggregate cached verdicts into per-system tables and pairwise win rates."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean, pstdev
from typing import Any

from rosetta_bone.storyteller.judge.heuristics import analyze
from rosetta_bone.storyteller.judge.inputs import Story
from rosetta_bone.storyteller.judge.judge import Judge, Pair
from rosetta_bone.storyteller.judge.rubric import COMEDIC_MODES, LEAD_SENSES

_NUMERIC = ("overall", "voice", "humor", "coherence")


def _rate(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 3) if flags else 0.0


def _ci95(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return round(1.96 * pstdev(xs) / math.sqrt(len(xs)), 2)


def per_story(judge: Judge, stories: list[Story], repeats: int,
              violations: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """One row per story: verdicts averaged over repeats, plus heuristics.

    Stories with no cached verdict (a failed call) are skipped.
    """
    rows = []
    for s in stories:
        verdicts = [r["verdict"] for i in range(repeats)
                    if (r := judge.cached(judge.score_key(s, i))) is not None]
        if not verdicts:
            continue
        v0 = verdicts[0]
        row: dict[str, Any] = {
            "system": s.system, "prompt": s.prompt, "sample": s.sample,
            "category": s.category, "form": s.form, "sha": s.sha,
            "n_verdicts": len(verdicts),
        }
        for f in _NUMERIC:
            row[f] = round(mean(v[f] for v in verdicts), 3)
        row["overall_spread"] = max(v["overall"] for v in verdicts) - min(
            v["overall"] for v in verdicts)
        # Categorical fields come from the first verdict; flags use any().
        row["modes"] = v0["modes"]
        row["primary_mode"] = v0["primary_mode"]
        row["lead_sense"] = v0["lead_sense"]
        row["sense_order_fits"] = v0["sense_order_fits"]
        row["repetition"] = v0["repetition"]
        row["glitch"] = any(v["glitches"] for v in verdicts)
        row["glitches"] = v0["glitches"]
        row["winks"] = any(v["winks"] for v in verdicts)
        row["wink_quote"] = next((v["wink_quote"] for v in verdicts if v["winks"]), "")
        row["on_prompt"] = all(v["on_prompt"] for v in verdicts)
        row["rationale"] = v0["rationale"]
        row["heuristics"] = analyze(s.story, violations).to_dict()
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary numbers for one group of per-story rows."""
    n = len(rows)
    if n == 0:
        return {"n_stories": 0}
    overall = [r["overall"] for r in rows]
    out: dict[str, Any] = {"n_stories": n}
    out["overall_mean"] = round(mean(overall), 2)
    out["overall_ci95"] = _ci95(overall)
    for f in ("voice", "humor", "coherence"):
        out[f"{f}_mean"] = round(mean(r[f] for r in rows), 2)
    out["glitch_rate"] = _rate([r["glitch"] for r in rows])
    out["glitch_rate_script"] = _rate([bool(r["heuristics"]["glitch_tokens"]) for r in rows])
    out["loop_rate"] = _rate([r["repetition"] in ("mild_loop", "severe_loop") for r in rows])
    out["severe_loop_rate"] = _rate([r["repetition"] == "severe_loop" for r in rows])
    out["repeated_4gram_mean"] = round(mean(r["heuristics"]["repeated_4gram_ratio"]
                                            for r in rows), 3)
    out["wink_rate"] = _rate([r["winks"] for r in rows])
    out["on_prompt_rate"] = _rate([r["on_prompt"] for r in rows])
    out["sense_order_fit_rate"] = _rate([r["sense_order_fits"] for r in rows])
    out["persona_violation_rate"] = _rate([bool(r["heuristics"]["persona_violations"])
                                           for r in rows])
    out["modes_per_story"] = round(mean(len(r["modes"]) for r in rows), 2)
    out["mode_presence"] = {m: _rate([m in r["modes"] for r in rows]) for m in COMEDIC_MODES}
    pm = Counter(r["primary_mode"] for r in rows)
    out["primary_mode"] = {m: pm.get(m, 0) for m in (*COMEDIC_MODES, "none")}
    ls = Counter(r["lead_sense"] for r in rows)
    out["lead_sense"] = {s: ls.get(s, 0) for s in LEAD_SENSES}
    out["words_mean"] = round(mean(r["heuristics"]["words"] for r in rows))
    multi = [r for r in rows if r["n_verdicts"] > 1]
    if multi:
        # Stability check: how far apart repeat verdicts on one story land.
        out["repeat_overall_spread_mean"] = round(mean(r["overall_spread"] for r in multi), 2)
    return out


def summarize_by_system(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["system"]].append(r)
    out = {}
    for system, rs in groups.items():
        s = summarize(rs)
        cats = sorted({r["category"] for r in rs if r["category"]})
        if len(cats) > 1:
            s["by_category"] = {
                c: {k: v for k, v in summarize([r for r in rs if r["category"] == c]).items()
                    if k in ("n_stories", "overall_mean", "humor_mean", "voice_mean",
                             "glitch_rate", "loop_rate")}
                for c in cats
            }
        out[system] = s
    return out


def summarize_pairs(judge: Judge, pairs: list[Pair], both_orders: bool) -> dict[str, Any]:
    if not pairs:
        return {}
    a_sys, b_sys = pairs[0].a.system, pairs[0].b.system
    outcomes = []
    per_prompt: dict[str, Counter] = defaultdict(Counter)
    for p in pairs:
        o = judge.pair_outcome(p, both_orders)
        if o is None:
            continue
        outcomes.append(o)
        per_prompt[p.a.prompt][o] += 1
    c = Counter(outcomes)
    n = len(outcomes)
    win_rate = round((c["a"] + 0.5 * c["tie"]) / n, 3) if n else None
    return {
        "a": a_sys, "b": b_sys, "n_pairs": n, "both_orders": both_orders,
        "a_wins": c["a"], "b_wins": c["b"], "ties": c["tie"],
        "a_win_rate": win_rate,
        "per_prompt": {k: dict(v) for k, v in per_prompt.items()},
    }


def format_scores(summary: dict[str, Any]) -> str:
    """Markdown table, one row per system, best overall first."""
    systems = sorted(summary, key=lambda s: -summary[s].get("overall_mean", 0))
    head = ("| system | n | overall | ±95% | voice | humor | coherence | glitch | "
            "glitch (script) | loop | wink | modes/story | sense fits |")
    lines = [head, "|" + "---|" * 13]
    for s in systems:
        x = summary[s]
        if not x.get("n_stories"):
            continue
        lines.append(
            f"| {s} | {x['n_stories']} | {x['overall_mean']:.2f} | {x['overall_ci95']:.2f} | "
            f"{x['voice_mean']:.2f} | {x['humor_mean']:.2f} | {x['coherence_mean']:.2f} | "
            f"{x['glitch_rate']:.0%} | {x['glitch_rate_script']:.0%} | {x['loop_rate']:.0%} | "
            f"{x['wink_rate']:.0%} | {x['modes_per_story']:.2f} | "
            f"{x['sense_order_fit_rate']:.0%} |"
        )
    lines.append("")
    lines.append("Comedic modes present (share of stories):")
    lines.append("")
    lines.append("| system | " + " | ".join(COMEDIC_MODES) + " |")
    lines.append("|" + "---|" * (len(COMEDIC_MODES) + 1))
    for s in systems:
        mp = summary[s].get("mode_presence")
        if mp:
            lines.append(f"| {s} | " + " | ".join(f"{mp[m]:.0%}" for m in COMEDIC_MODES) + " |")
    spreads = {s: summary[s]["repeat_overall_spread_mean"] for s in systems
               if "repeat_overall_spread_mean" in summary[s]}
    if spreads:
        lines.append("")
        lines.append("Judge stability (mean gap between repeat verdicts on the same story, "
                     "overall 1-10): " + ", ".join(f"{s} {v:.2f}" for s, v in spreads.items()))
    return "\n".join(lines)


def format_pairs(p: dict[str, Any]) -> str:
    if not p or not p.get("n_pairs"):
        return "No completed pairs."
    orders = "both orders" if p["both_orders"] else "one blind order"
    return (
        f"{p['a']} vs {p['b']}: {p['n_pairs']} pairs ({orders}). "
        f"{p['a']} wins {p['a_wins']}, {p['b']} wins {p['b_wins']}, ties {p['ties']}. "
        f"Win rate for {p['a']}: {p['a_win_rate']:.0%} (ties count half)."
    )
