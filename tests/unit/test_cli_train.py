import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rosetta_bone.storyteller.cli import app

runner = CliRunner()


def test_train_help():
    r = runner.invoke(app, ["train", "--help"])
    assert r.exit_code == 0
    assert "iters" in r.output

_CFG = """
[paths]
data_dir = "{d}"
raw_dir = "{d}/raw"
chunks_dir = "{d}/chunks"
embeddings_dir = "{d}/embeddings"
sft_dir = "{d}/sft"
adapter_dir = "{d}/adapters/t"

[retrieval]
embedding_model = "x"
similarity_threshold = 0.3

[sft]
model = "x"
max_requests_per_run = 1
requests_per_minute = 1
batch_size_max = 1

[train]
base_model = "m"
rank = 4
alpha = 8.0
iters = 10
batch_size = 1
learning_rate = 0.001
target_modules = {targets}

[infer]
temperature = 0.5
top_p = 0.9
max_tokens = 100
repetition_penalty = 1.0
"""


def _setup(tmp_path: Path, targets: str = '["q_proj", "v_proj"]') -> Path:
    sft = tmp_path / "sft"
    sft.mkdir()
    row = json.dumps({"messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "woof"},
    ]})
    (sft / "train.jsonl").write_text(row + "\n")
    (sft / "valid.jsonl").write_text(row + "\n")
    cfg = tmp_path / "c.toml"
    cfg.write_text(_CFG.format(d=tmp_path, targets=targets))
    return cfg


def _fake_mlx(lora_parameters_override=None):
    """Stand-in for the mlx_lm.lora process: parses argv, reads the
    --config file the way mlx-lm does, and writes adapter_config.json
    the way mlx-lm's save_config does."""
    from unittest.mock import MagicMock

    def fake_popen(argv, **_):
        arg = lambda flag: argv[argv.index(flag) + 1]  # noqa: E731
        sent = json.loads(Path(arg("--config")).read_text())
        lp = lora_parameters_override or sent["lora_parameters"]
        Path(arg("--adapter-path"), "adapter_config.json").write_text(json.dumps({
            "num_layers": int(arg("--num-layers")), "optimizer": arg("--optimizer"),
            "max_seq_length": int(arg("--max-seq-length")),
            "mask_prompt": "--mask-prompt" in argv, "lora_parameters": lp,
        }))
        proc = MagicMock()
        proc.stdout = iter(["Trainable parameters: 0.01% (0.1M/8000M)\n"])
        proc.wait.return_value = 0
        return proc

    return fake_popen


def _patches(monkeypatch, fake_popen):
    import rosetta_bone.storyteller.sft.stats as stats
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        stats, "count_corpus_tokens", lambda p: {"assistant": 1, "user": 1},
    )


def test_train_records_settings_sent_and_used(tmp_path: Path, monkeypatch):
    cfg = _setup(tmp_path)
    _patches(monkeypatch, _fake_mlx())
    r = runner.invoke(app, ["train", "--iters", "10", "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    meta = json.loads((tmp_path / "adapters/t/latest/metadata.json").read_text())
    assert meta["rank"] == 4 and meta["alpha"] == 8.0 and meta["scale"] == 2.0
    assert meta["lora_keys"] == ["self_attn.q_proj", "self_attn.v_proj"]
    assert meta["optimizer"] == "adam" and meta["num_layers"] == 8
    assert meta["mlx_adapter_config"]["lora_parameters"]["rank"] == 4
    assert meta["settings_match_mlx"] is True
    assert "WARNING" not in r.output


def test_train_warns_when_mlx_ignores_settings(tmp_path: Path, monkeypatch):
    cfg = _setup(tmp_path)
    # What happened before rm-train-config: mlx-lm fell back to defaults.
    _patches(monkeypatch, _fake_mlx({"rank": 8, "dropout": 0.0, "scale": 20.0}))
    r = runner.invoke(app, ["train", "--iters", "10", "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    assert "WARNING: lora_parameters.rank" in r.output
    meta = json.loads((tmp_path / "adapters/t/latest/metadata.json").read_text())
    assert meta["settings_match_mlx"] is False


@pytest.mark.parametrize("targets", ['["qproj"]', "[]"])
def test_train_rejects_bad_target_modules_before_training(tmp_path, monkeypatch, targets):
    cfg = _setup(tmp_path, targets)
    called = []
    _patches(monkeypatch, lambda *a, **k: called.append(a))
    r = runner.invoke(app, ["train", "--config", str(cfg)])
    assert r.exit_code == 2
    assert "Bad [train] config" in r.output
    assert not called


def _remote_cfg(tmp_path: Path, extra_train: str = "") -> Path:
    cfg = _setup(
        tmp_path,
        targets='["q_proj", "gate_proj"]\ndropout = 0.05\nnum_layers = 4\n'
                'max_seq_length = 512' + extra_train,
    )
    cfg.write_text(cfg.read_text().replace("[infer]", """[train.remote]
base_model = "hf/m"
image = "img"
gpu_type = "gpu"
bucket = "b"
endpoint_url = "https://r2"
pod_timeout_seconds = 60

[infer]"""))
    return cfg


def test_train_remote_sends_lora_settings_from_config(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from rosetta_bone.storyteller.train.remote import orchestrator

    # sft.stats loads a tiktoken encoding at import time (a download);
    # token counts are not what this test is about.
    fake_stats = ModuleType("rosetta_bone.storyteller.sft.stats")
    fake_stats.count_corpus_tokens = lambda _p: {"assistant": 1, "user": 1}
    monkeypatch.setitem(sys.modules, "rosetta_bone.storyteller.sft.stats", fake_stats)
    sent = {}

    def fake_remote_train(
        *, remote_cfg, train_path, valid_path, adapter_dir, hyperparams, backend=None,
    ):
        sent.update(hyperparams)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        # What peft_to_mlx writes for this adapter.
        (adapter_dir / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": 4,
            "lora_parameters": {"rank": 4, "dropout": 0.05, "scale": 2.0,
                                "keys": ["mlp.gate_proj", "self_attn.q_proj"]},
        }))
        return SimpleNamespace(adapter_key="k", pod_id="p", gpu_type="gpu", image="img",
                               pod_seconds=1.0, short_circuit=False,
                               backend=backend or remote_cfg.backend)

    monkeypatch.setattr(orchestrator, "remote_train", fake_remote_train)
    r = runner.invoke(app, ["train", "--remote", "--config", str(_remote_cfg(tmp_path))])
    assert r.exit_code == 0, r.output
    assert sent["target_modules"] == ["q_proj", "gate_proj"]
    assert (sent["dropout"], sent["num_layers"], sent["max_seq_length"]) == (0.05, 4, 512)
    assert (sent["rank"], sent["alpha"]) == (4, 8.0)
    assert "WARNING" not in r.output
    meta = json.loads((tmp_path / "adapters/t/latest/metadata.json").read_text())
    assert meta["settings_match_mlx"] is True
    assert meta["remote"]["key"] == "k"


def test_train_remote_refuses_mask_prompt(tmp_path):
    cfg = _remote_cfg(tmp_path, extra_train="\nmask_prompt = true")
    r = runner.invoke(app, ["train", "--remote", "--config", str(cfg)])
    assert r.exit_code == 2
    assert "mask_prompt" in r.output


def test_train_backend_flag_implies_remote_and_passes_through(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from rosetta_bone.storyteller.train.remote import orchestrator

    fake_stats = ModuleType("rosetta_bone.storyteller.sft.stats")
    fake_stats.count_corpus_tokens = lambda _p: {"assistant": 1, "user": 1}
    monkeypatch.setitem(sys.modules, "rosetta_bone.storyteller.sft.stats", fake_stats)
    seen = {}

    def fake_remote_train(*, remote_cfg, adapter_dir, backend=None, **_kw):
        seen["backend"] = backend
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": 4,
            "lora_parameters": {"rank": 4, "dropout": 0.05, "scale": 2.0,
                                "keys": ["mlp.gate_proj", "self_attn.q_proj"]},
        }))
        return SimpleNamespace(adapter_key="k", pod_id="p", gpu_type="gpu", image="img",
                               pod_seconds=1.0, short_circuit=False, backend=backend)

    monkeypatch.setattr(orchestrator, "remote_train", fake_remote_train)
    r = runner.invoke(
        app, ["train", "--backend", "runpod", "--config", str(_remote_cfg(tmp_path))],
    )
    assert r.exit_code == 0, r.output
    assert seen["backend"] == "runpod"
    meta = json.loads((tmp_path / "adapters/t/latest/metadata.json").read_text())
    assert meta["remote"]["backend"] == "runpod"
