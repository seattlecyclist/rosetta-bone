"""Tests for the LLM judge. No network: the Anthropic client is faked."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rosetta_bone.storyteller.cli import app
from rosetta_bone.storyteller.judge.heuristics import (
    analyze,
    glitch_tokens,
    repeated_ngram_ratio,
)
from rosetta_bone.storyteller.judge.inputs import load_stories, parse_spec
from rosetta_bone.storyteller.judge.judge import Judge, blind_order, build_pairs
from rosetta_bone.storyteller.judge.report import (
    format_pairs,
    format_scores,
    per_story,
    summarize_by_system,
    summarize_pairs,
)
from rosetta_bone.storyteller.judge.rubric import (
    COMEDIC_MODES,
    SCORE_SCHEMA,
    normalize_score,
    score_system_prompt,
)

runner = CliRunner()


def _verdict(**over):
    v = {
        "modes": ["delusion"], "primary_mode": "delusion", "lead_sense": "sound",
        "sense_order_fits": True, "glitches": [], "repetition": "comic",
        "winks": False, "wink_quote": "", "voice": 4, "humor": 4, "coherence": 4,
        "on_prompt": True, "overall": 7, "rationale": "Solid.",
    }
    v.update(over)
    return v


class FakeClient:
    """Mimics client.messages.create. Scores by a marker in the story text;
    pairwise prefers whichever story contains GOOD."""

    def __init__(self, stop_reason="end_turn"):
        self.calls = []
        self.stop_reason = stop_reason
        self.messages = self
        self.batches = FakeBatches(self)

    def create(self, **kw):
        self.calls.append(kw)
        user = kw["messages"][0]["content"]
        schema = kw["output_config"]["format"]["schema"]
        if "winner" in schema["properties"]:
            s1 = user.split("<story_1>")[1].split("</story_1>")[0]
            s2 = user.split("<story_2>")[1].split("</story_2>")[0]
            if "GOOD" in s1 and "GOOD" not in s2:
                w = "1"
            elif "GOOD" in s2 and "GOOD" not in s1:
                w = "2"
            else:
                w = "tie"
            body = {"winner": w, "reason": "because"}
        else:
            m = re.search(r"SCORE(\d+)", user)
            overall = int(m.group(1)) if m else 6
            body = _verdict(overall=overall, glitches=["절"] if "절" in user else [])
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=json.dumps(body))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=50,
                                  cache_read_input_tokens=80),
        )


class FakeBatches:
    """Mimics client.messages.batches: answers each request with create()."""

    def __init__(self, client, polls_before_end=0):
        self.client = client
        self.created = []
        self.retrieves = 0
        self.polls_before_end = polls_before_end
        self._results = {}

    def create(self, requests):
        bid = f"msgbatch_{len(self.created)}"
        self.created.append(requests)
        out = []
        for r in requests:
            msg = self.client.create(**r["params"])
            out.append(SimpleNamespace(custom_id=r["custom_id"],
                                       result=SimpleNamespace(type="succeeded", message=msg)))
        self._results[bid] = out
        return SimpleNamespace(id=bid)

    def retrieve(self, bid):
        self.retrieves += 1
        done = self.retrieves > self.polls_before_end
        return SimpleNamespace(processing_status="ended" if done else "in_progress",
                               request_counts=None)

    def results(self, bid):
        return iter(self._results[bid])


def _write_eval(path: Path, adapter: str, stories: list[tuple[str, str]]) -> Path:
    path.write_text(json.dumps({
        "adapter_dir": f"data/adapters/x/{adapter}",
        "results": [{"prompt": p, "form": "diary", "category": "novel", "story": s}
                    for p, s in stories],
    }))
    return path


# ---------- rubric ----------

def test_schema_fields_all_required_and_closed():
    assert set(SCORE_SCHEMA["required"]) == set(SCORE_SCHEMA["properties"])
    assert SCORE_SCHEMA["additionalProperties"] is False


def test_system_prompt_embeds_persona_and_modes():
    sp = score_system_prompt("PERSONA TEXT HERE")
    assert "PERSONA TEXT HERE" in sp
    for m in COMEDIC_MODES:
        assert f"- {m}:" in sp


def test_normalize_clamps_and_applies_caps():
    v = normalize_score(_verdict(voice=9, humor=0, overall=12, glitches=["OptionsResolver"]))
    assert v["voice"] == 5 and v["humor"] == 1
    assert v["overall"] == 5  # any glitch caps at 5
    v = normalize_score(_verdict(overall=8, repetition="severe_loop"))
    assert v["overall"] == 3


def test_normalize_orders_modes_and_includes_primary():
    v = normalize_score(_verdict(modes=["dissociator", "delusion", "delusion"],
                                 primary_mode="coward"))
    assert v["modes"] == ["delusion", "coward", "dissociator"]
    assert normalize_score(_verdict(winks=False, wink_quote="x"))["wink_quote"] == ""


# ---------- heuristics ----------

def test_glitch_tokens_catch_foreign_script_and_code():
    g = glitch_tokens("The mailman 절 came. OptionsResolver. BACON! getValue. McDonald.")
    assert "절" in g and "OptionsResolver" in g and "getValue" in g
    assert "BACON" not in g and "McDonald" not in g


def test_glitch_tokens_allow_accents_and_dog_caps():
    assert glitch_tokens("Café. BARK BARK. Ding-dong! Naïve squirrel.") == []


def test_repeated_ngram_ratio_separates_loops_from_clean_text():
    clean = "The door opens. I run to it. The mailman is here and I bark at him twice."
    loop = " ".join(["I am the dog who keeps the couch safe."] * 6)
    assert repeated_ngram_ratio(clean) == 0.0
    assert repeated_ngram_ratio(loop) > 0.5


def test_analyze_reports_persona_violations():
    h = analyze("A vast olfactory plume.", ("olfactory",))
    assert h.persona_violations == ["olfactory"]


# ---------- inputs ----------

def test_parse_spec():
    assert parse_spec("v11=data/x.json") == ("v11", Path("data/x.json"))
    assert parse_spec("data/x.json") == (None, Path("data/x.json"))


def test_load_eval_payload_labels_by_adapter(tmp_path):
    f = _write_eval(tmp_path / "eval-abc.json", "20260516T195645Z",
                    [("the moon", "Moon."), ("bacon", "Bacon.")])
    stories = load_stories([str(f)])
    assert {s.system for s in stories} == {"20260516T195645Z"}
    assert stories[0].category == "novel" and stories[0].sample == 0


def test_load_jsonl_numbers_samples_and_merges_labels(tmp_path):
    f1 = tmp_path / "a.jsonl"
    f1.write_text("\n".join(json.dumps({"prompt": "moon", "text": f"s{i}"}) for i in range(3)))
    f2 = tmp_path / "b.jsonl"
    f2.write_text(json.dumps({"prompt": "moon", "output": "s3"}))
    stories = load_stories([f"base={f1}", f"base={f2}"])
    assert [s.sample for s in stories] == [0, 1, 2, 3]
    assert {s.system for s in stories} == {"base"}


def test_load_rejects_rows_without_story(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps([{"prompt": "moon"}]))
    with pytest.raises(ValueError):
        load_stories([str(f)])


def test_sha_ignores_label(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text(json.dumps({"prompt": "moon", "story": "x"}))
    a, = load_stories([f"one={f}"])
    b, = load_stories([f"two={f}"])
    assert a.sha == b.sha


# ---------- judge ----------

def _stories(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"prompt": "moon", "story": "SCORE8 GOOD moon", "sample": 0},
        {"prompt": "moon", "story": "SCORE4 meh 절", "sample": 1},
    ]))
    return load_stories([f"sys={f}"])


def test_score_caches_and_skips_repeat_calls(tmp_path):
    client = FakeClient()
    cache = tmp_path / "v.jsonl"
    stories = _stories(tmp_path)
    j = Judge(client, persona="P", cache_path=cache)
    j.score_all(stories, workers=2)
    assert len(client.calls) == 2
    # Fresh judge, same cache file: no new calls.
    j2 = Judge(client, persona="P", cache_path=cache)
    assert j2.pending_scores(stories, 1) == 0
    j2.score_all(stories)
    assert len(client.calls) == 2
    # A different judge model is a different cache key.
    j3 = Judge(client, persona="P", cache_path=cache, model="claude-sonnet-5-5")
    assert j3.pending_scores(stories, 1) == 2


def test_request_shape(tmp_path):
    client = FakeClient()
    Judge(client, persona="P", cache_path=tmp_path / "v.jsonl", effort="low").score(
        _stories(tmp_path)[0])
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kw and "thinking" not in kw


def test_refusal_is_recorded_as_failure_not_cached(tmp_path):
    client = FakeClient(stop_reason="refusal")
    j = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl")
    stories = _stories(tmp_path)
    j.score_all(stories)
    assert len(j.usage.failures) == 2
    assert j.pending_scores(stories, 1) == 2


def test_repeats_make_separate_calls_and_report_spread(tmp_path):
    client = FakeClient()
    j = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl")
    stories = _stories(tmp_path)
    j.score_all(stories, repeats=2)
    assert len(client.calls) == 4
    rows = per_story(j, stories, repeats=2)
    assert all(r["n_verdicts"] == 2 for r in rows)
    s = summarize_by_system(rows)["sys"]
    assert s["repeat_overall_spread_mean"] == 0
    assert s["glitch_rate"] == 0.5 and s["glitch_rate_script"] == 0.5
    assert s["overall_mean"] == pytest.approx((8 + 4) / 2)  # 4 not capped below 5


def test_pairs_both_orders_and_outcome(tmp_path):
    fa, fb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    fa.write_text("\n".join(json.dumps({"prompt": p, "story": f"GOOD {p}"})
                            for p in ("moon", "bacon", "vet")))
    fb.write_text("\n".join(json.dumps({"prompt": p, "story": f"meh {p}"})
                            for p in ("moon", "bacon")))
    stories = load_stories([f"good={fa}", f"meh={fb}"])
    pairs = build_pairs(stories, "good", "meh")
    assert len(pairs) == 2  # vet has no partner
    client = FakeClient()
    j = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl")
    j.compare_all(pairs, both_orders=True)
    assert len(client.calls) == 4
    summary = summarize_pairs(j, pairs, both_orders=True)
    assert summary["a_wins"] == 2 and summary["a_win_rate"] == 1.0
    assert "good wins 2" in format_pairs(summary)
    # Reversed labels read the same cache and flip the result.
    rev = build_pairs(stories, "meh", "good")
    assert summarize_pairs(j, rev, both_orders=True)["b_wins"] == 2
    assert len(client.calls) == 4


def test_split_orders_count_as_tie(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"prompt": "moon", "story": "x"}))
    g = tmp_path / "t.jsonl"
    g.write_text(json.dumps({"prompt": "moon", "story": "y"}))
    stories = load_stories([f"a={f}", f"b={g}"])
    (pair,) = build_pairs(stories, "a", "b")

    class AlwaysFirst(FakeClient):
        def create(self, **kw):
            r = super().create(**kw)
            r.content[1].text = json.dumps({"winner": "1", "reason": "first"})
            return r

    j = Judge(AlwaysFirst(), persona="P", cache_path=tmp_path / "v.jsonl")
    j.compare_all([pair], both_orders=True)
    assert j.pair_outcome(pair, both_orders=True) == "tie"
    assert blind_order(pair) in ("ab", "ba")


def test_format_scores_table(tmp_path):
    j = Judge(FakeClient(), persona="P", cache_path=tmp_path / "v.jsonl")
    stories = _stories(tmp_path)
    j.score_all(stories)
    table = format_scores(summarize_by_system(per_story(j, stories, 1)))
    assert table.startswith("| system |") and "| sys | 2 |" in table


# ---------- CLI ----------

def _config(tmp_path: Path) -> Path:
    src = Path("config/default.toml").read_text()
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(src.replace('data_dir = "data"', f'data_dir = "{tmp_path / "data"}"'))
    return cfg


def test_cli_dry_run_makes_no_calls(tmp_path, monkeypatch):
    f = _write_eval(tmp_path / "eval-x.json", "v11", [("moon", "Moon.")])

    def boom(*a, **k):
        raise AssertionError("dry run must not build a client")

    monkeypatch.setattr("anthropic.Anthropic", boom)
    res = runner.invoke(app, ["judge", "score", str(f), "--dry-run",
                              "--config", str(_config(tmp_path))])
    assert res.exit_code == 0, res.output
    assert "1 judge call(s)" in res.output


def test_cli_score_and_compare_end_to_end(tmp_path, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr("anthropic.Anthropic", lambda *a, **k: client)
    a = _write_eval(tmp_path / "eval-a.json", "it200", [("moon", "GOOD SCORE8 moon")])
    b = _write_eval(tmp_path / "eval-b.json", "it2000", [("moon", "SCORE3 moon moon")])
    cfg = _config(tmp_path)

    res = runner.invoke(app, ["judge", "score", str(a), str(b), "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "| it200 | 1 | 8.00" in res.output
    out = list((tmp_path / "data" / "judge").glob("scores-*.json"))
    assert len(out) == 1
    payload = json.loads(out[0].read_text())
    assert set(payload["summary"]) == {"it200", "it2000"}

    res = runner.invoke(app, ["judge", "compare", str(a), str(b), "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "it200 wins 1" in res.output
    assert (tmp_path / "data" / "judge" / "verdicts.jsonl").exists()


# ---------- batches ----------

def test_batch_gives_same_verdicts_as_direct_calls(tmp_path):
    stories = _stories(tmp_path)
    direct = Judge(FakeClient(), persona="P", cache_path=tmp_path / "d.jsonl")
    direct.score_all(stories)
    client = FakeClient()
    batched = Judge(client, persona="P", cache_path=tmp_path / "b.jsonl", sleep=lambda s: None)
    batched.score_all(stories, batch=True)
    assert len(client.batches.created) == 1
    for s in stories:
        k = direct.score_key(s)
        assert batched.score_key(s) == k
        assert batched.cached(k)["verdict"] == direct.cached(k)["verdict"]
        assert batched.cached(k)["batch"] is True
        assert batched.cached(k)["usage"]["output_tokens"] == 50
    # Same request body as a direct call, except the 1-hour cache TTL.
    params = client.batches.created[0][0]["params"]
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert params["output_config"]["effort"] == "medium"
    # Batch pricing is half the direct price for the same tokens.
    assert abs(batched.usage.cost_usd * 2 - direct.usage.cost_usd) < 1e-9
    # Re-running costs nothing.
    batched.score_all(stories, batch=True)
    assert len(client.batches.created) == 1


def test_batch_pairs_record_winner_by_content(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"prompt": "moon", "story": "GOOD moon", "sample": 0, "system": "x"},
    ]))
    a = load_stories([f"A={f}"])
    g = tmp_path / "q.jsonl"
    g.write_text(json.dumps({"prompt": "moon", "story": "bad moon", "sample": 0}))
    b = load_stories([f"B={g}"])
    pairs = build_pairs(a + b, "A", "B")
    j = Judge(FakeClient(), persona="P", cache_path=tmp_path / "v.jsonl", sleep=lambda s: None)
    j.compare_all(pairs, batch=True)
    assert j.pair_outcome(pairs[0], True) == "a"


def test_interrupted_batch_is_resumed_not_resubmitted(tmp_path):
    stories = _stories(tmp_path)
    client = FakeClient()
    client.batches.polls_before_end = 3

    class StopWaitingError(Exception):
        pass

    def stop(_):
        raise StopWaitingError

    j = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl", sleep=stop)
    with pytest.raises(StopWaitingError):
        j.score_all(stories, batch=True)
    assert len(client.batches.created) == 1

    j2 = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl", sleep=lambda s: None)
    assert j2.pending_scores(stories, 1) == 2
    j2.score_all(stories, batch=True)
    assert len(client.batches.created) == 1  # picked up, not paid for twice
    assert j2.pending_scores(stories, 1) == 0


def test_batch_refusal_is_a_failure_not_cached(tmp_path):
    client = FakeClient(stop_reason="refusal")
    j = Judge(client, persona="P", cache_path=tmp_path / "v.jsonl", sleep=lambda s: None)
    stories = _stories(tmp_path)
    j.score_all(stories, batch=True)
    assert len(j.usage.failures) == 2
    assert j.pending_scores(stories, 1) == 2


def test_duplicate_stories_are_judged_once(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"prompt": "moon", "story": "same", "sample": 0}))
    stories = load_stories([f"x={f}", f"y={f}"])
    client = FakeClient()
    Judge(client, persona="P", cache_path=tmp_path / "v.jsonl").score_all(stories)
    assert len(client.calls) == 1


def test_estimate_cost_batch_is_half():
    from rosetta_bone.storyteller.judge.judge import estimate_cost

    full = estimate_cost("claude-opus-5-5", 100)
    assert full is not None and 1.0 < full < 4.0
    assert abs(estimate_cost("claude-opus-5-5", 100, batch=True) * 2 - full) < 1e-9
    assert estimate_cost("unknown-model", 1) is None


def test_direct_calls_warm_the_cache_with_one_call_first(tmp_path):
    import threading
    import time as _time

    class Tracking(FakeClient):
        def __init__(self):
            super().__init__()
            self.lock = threading.Lock()
            self.in_flight = 0
            self.overlap_on_first = None

        def create(self, **kw):
            with self.lock:
                self.in_flight += 1
                first = not self.calls
                if first:
                    self.overlap_on_first = False
            _time.sleep(0.02)
            with self.lock:
                if first and self.in_flight > 1:
                    self.overlap_on_first = True
                self.in_flight -= 1
            return super().create(**kw)

    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps({"prompt": "moon", "story": f"SCORE{i} s{i}",
                                       "sample": i}) for i in range(5)))
    client = Tracking()
    Judge(client, persona="P", cache_path=tmp_path / "v.jsonl").score_all(
        load_stories([f"x={f}"]), workers=4)
    assert len(client.calls) == 5
    assert client.overlap_on_first is False
