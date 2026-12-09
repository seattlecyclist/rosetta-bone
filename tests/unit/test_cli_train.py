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
