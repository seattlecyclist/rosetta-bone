import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rosetta_bone.common.config import load_config
from rosetta_bone.storyteller.train.lora import (
    MLX_CONFIG_NAME,
    LoraSettings,
    build_train_argv,
    check_adapter_config,
    mlx_lora_keys,
    train,
    write_mlx_config,
)

QV = LoraSettings(rank=4, alpha=8.0, target_modules=("q_proj", "v_proj"))


def _argv(tmp_path: Path, settings: LoraSettings = QV) -> list[str]:
    return build_train_argv(
        base_model="mlx-community/foo",
        data_dir=tmp_path / "data" / "sft",
        adapter_dir=tmp_path / "adapter",
        settings=settings,
        config_path=tmp_path / "adapter" / MLX_CONFIG_NAME,
        iters=200, batch_size=4, learning_rate=1e-5,
    )


def test_build_train_argv_includes_required_flags(tmp_path: Path):
    argv = _argv(tmp_path)
    s = " ".join(argv)
    assert "mlx_lm.lora" in argv
    assert "--train" in argv
    assert "--model" in argv and "mlx-community/foo" in s
    assert "--iters" in argv and "200" in argv
    assert "--batch-size" in argv and "4" in argv
    assert "--adapter-path" in argv
    # mlx-lm has no --lora-layers flag; passing it would error with
    # "unrecognized arguments". Guard against accidental re-addition.
    assert "--lora-layers" not in argv
    # --grad-checkpoint was removed once peak memory was measured at
    # ~9.7 GB on 32 GB. Re-add it if any future train run OOMs.
    assert "--grad-checkpoint" not in argv
    assert argv[argv.index("--max-seq-length") + 1] == "1024"
    assert argv[argv.index("--num-layers") + 1] == "8"
    assert argv[argv.index("--optimizer") + 1] == "adam"
    # rank/scale/keys have no CLI flags in mlx-lm; they must arrive via --config.
    assert argv[argv.index("--config") + 1].endswith(MLX_CONFIG_NAME)
    assert "--mask-prompt" not in argv


def test_build_train_argv_follows_settings(tmp_path: Path):
    s = LoraSettings(
        rank=16, alpha=32.0, target_modules=("q_proj",), num_layers=16,
        max_seq_length=2048, optimizer="adamw", mask_prompt=True,
    )
    argv = _argv(tmp_path, s)
    assert argv[argv.index("--num-layers") + 1] == "16"
    assert argv[argv.index("--max-seq-length") + 1] == "2048"
    assert argv[argv.index("--optimizer") + 1] == "adamw"
    assert "--mask-prompt" in argv


def test_mlx_lora_keys_maps_bare_names_to_block_paths():
    assert mlx_lora_keys(["q_proj", "v_proj"]) == ["self_attn.q_proj", "self_attn.v_proj"]
    assert mlx_lora_keys(["gate_proj", "down_proj"]) == ["mlp.gate_proj", "mlp.down_proj"]
    # Full paths pass through; duplicates collapse.
    assert mlx_lora_keys(["self_attn.q_proj", "q_proj"]) == ["self_attn.q_proj"]


@pytest.mark.parametrize("bad", [[], ["qproj"], ["lm_head"]])
def test_mlx_lora_keys_rejects_unknown_or_empty(bad):
    with pytest.raises(ValueError):
        mlx_lora_keys(bad)


def test_scale_uses_peft_convention():
    assert QV.scale == 2.0
    assert LoraSettings(rank=8, alpha=160.0, target_modules=("q_proj",)).scale == 20.0


def test_write_mlx_config_is_yaml_with_complete_lora_parameters(tmp_path: Path):
    yaml = pytest.importorskip("yaml")
    p = write_mlx_config(QV, tmp_path / MLX_CONFIG_NAME)
    # mlx-lm loads --config with yaml.SafeLoader and does not merge
    # nested dicts with its defaults, so every key must be present.
    loaded = yaml.safe_load(p.read_text())
    assert loaded == {"lora_parameters": {
        "rank": 4, "scale": 2.0, "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"],
    }}


def _mlx_adapter_config(settings: LoraSettings, **over) -> dict:
    cfg = {
        "num_layers": settings.num_layers,
        "max_seq_length": settings.max_seq_length,
        "optimizer": settings.optimizer,
        "mask_prompt": settings.mask_prompt,
        "lora_parameters": settings.lora_parameters(),
    }
    cfg.update(over)
    return cfg


def test_check_adapter_config_agrees(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text(json.dumps(_mlx_adapter_config(QV)))
    assert check_adapter_config(QV, tmp_path) == []


def test_check_adapter_config_flags_the_old_silent_defaults(tmp_path: Path):
    # Exactly what v11's adapter_config.json held: mlx-lm defaults, no keys.
    v11 = _mlx_adapter_config(
        QV, lora_parameters={"rank": 8, "dropout": 0.0, "scale": 20.0},
    )
    (tmp_path / "adapter_config.json").write_text(json.dumps(v11))
    problems = check_adapter_config(QV, tmp_path)
    joined = "\n".join(problems)
    assert "rank" in joined and "scale" in joined and "keys" in joined


def test_check_adapter_config_missing_file(tmp_path: Path):
    assert check_adapter_config(QV, tmp_path)


def test_settings_from_config_files_reproduce_v11():
    # Both shipped configs must describe what v1-v11 and kids-v1 really
    # trained with (read from their adapter_config.json on the Mac):
    # rank 8, scale 20.0, all seven projections, top 8 blocks, adam.
    root = Path(__file__).resolve().parents[2]
    for name in ("default.toml", "default-kids.toml"):
        s = LoraSettings.from_train_config(load_config(root / "config" / name).train)
        assert s.rank == 8 and s.scale == 20.0, name
        assert sorted(s.keys) == sorted([
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ]), name
        assert (s.num_layers, s.max_seq_length, s.optimizer, s.dropout, s.mask_prompt) \
            == (8, 1024, "adam", 0.0, False), name


def test_from_train_config_reads_every_field():
    cfg = SimpleNamespace(
        rank=16, alpha=8.0, target_modules=["q_proj"], dropout=0.1, num_layers=4,
        max_seq_length=512, optimizer="adamw", mask_prompt=True,
    )
    s = LoraSettings.from_train_config(cfg)
    assert s.record() == {
        "rank": 16, "alpha": 8.0, "scale": 0.5, "dropout": 0.1,
        "target_modules": ["q_proj"], "lora_keys": ["self_attn.q_proj"],
        "num_layers": 4, "max_seq_length": 512, "optimizer": "adamw",
        "mask_prompt": True,
    }


def test_train_invokes_subprocess_and_writes_log_and_config(tmp_path: Path):
    # train() tees mlx-lm's stdout to both the parent terminal and
    # <adapter_dir>/train.log, so we mock subprocess.Popen and assert
    # the log file was written.
    fake_lines = [
        "Iter 10: Train loss 1.0, It/sec 0.1, Tokens/sec 100, "
        "Trained Tokens 1000, Peak mem 1.0 GB\n",
        "Iter 20: Train loss 0.9, It/sec 0.1, Tokens/sec 100, "
        "Trained Tokens 2000, Peak mem 1.0 GB\n",
    ]
    fake_proc = MagicMock()
    fake_proc.stdout = iter(fake_lines)
    fake_proc.wait.return_value = 0

    adapter_dir = tmp_path / "adapter"
    with patch("subprocess.Popen", return_value=fake_proc) as popen:
        result = train(
            base_model="m",
            train_data=tmp_path / "train.jsonl",
            valid_data=tmp_path / "valid.jsonl",
            adapter_dir=adapter_dir,
            settings=QV, iters=10, batch_size=1, learning_rate=1e-4,
        )
        assert popen.called
        assert result.returncode == 0
        argv = popen.call_args.args[0]

    log_path = adapter_dir / "train.log"
    assert log_path.exists()
    assert "Iter 10: Train loss 1.0" in log_path.read_text()
    cfg_path = Path(argv[argv.index("--config") + 1])
    assert cfg_path == adapter_dir / MLX_CONFIG_NAME
    assert json.loads(cfg_path.read_text())["lora_parameters"]["rank"] == 4
