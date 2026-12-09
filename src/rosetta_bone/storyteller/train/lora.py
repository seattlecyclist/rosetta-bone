"""Subprocess wrapper around `mlx_lm.lora`.

Subprocess (not `from mlx_lm.lora import ...`) because mlx-lm's internal
APIs change between releases; CLI args are the stable contract.

LoRA hyperparameters (rank, scale, dropout, target modules) have no CLI
flags in mlx-lm: they are only read from a YAML config file passed with
`--config`, under `lora_parameters`. Before rm-train-config this wrapper
never wrote that file, so every run silently used mlx-lm's defaults
(rank 8, scale 20.0, every linear layer in the block). We now write the
file from `[train]` in config/*.toml and check mlx-lm's own
`adapter_config.json` against it after the run.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Bare projection names (PEFT style, as in config/*.toml and the RunPod
# trainer) -> mlx-lm module paths inside one Llama-family transformer
# block. mlx-lm matches `lora_parameters.keys` against
# `block.named_modules()`, so a bare "q_proj" matches nothing and the run
# would train zero LoRA layers without complaint.
_LLAMA_BLOCK_MODULES: dict[str, str] = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}

MLX_CONFIG_NAME = "mlx_lora_config.yaml"


def mlx_lora_keys(target_modules: Sequence[str]) -> list[str]:
    """Map config target modules to mlx-lm `lora_parameters.keys`.

    Bare names are mapped through the Llama block layout; names that
    already contain a dot (e.g. "self_attn.q_proj") pass through, so a
    different architecture can be configured with full paths.
    """
    if not target_modules:
        raise ValueError("train.target_modules is empty; LoRA would train nothing")
    keys: list[str] = []
    for name in target_modules:
        if "." in name:
            key = name
        elif name in _LLAMA_BLOCK_MODULES:
            key = _LLAMA_BLOCK_MODULES[name]
        else:
            raise ValueError(
                f"unknown target module {name!r}; use one of "
                f"{sorted(_LLAMA_BLOCK_MODULES)} or a full path like 'self_attn.q_proj'",
            )
        if key not in keys:
            keys.append(key)
    return keys


@dataclass(frozen=True)
class LoraSettings:
    """The LoRA and optimiser settings handed to mlx-lm for one run.

    `alpha` follows the PEFT convention (as the RunPod trainer does):
    mlx-lm's `scale` multiplies the LoRA update directly, and
    scale = alpha / rank gives the same update magnitude as PEFT.
    """

    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    dropout: float = 0.0
    num_layers: int = 8
    max_seq_length: int = 1024
    optimizer: str = "adam"
    mask_prompt: bool = False

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def keys(self) -> list[str]:
        return mlx_lora_keys(self.target_modules)

    @classmethod
    def from_train_config(cls, train_cfg: Any) -> LoraSettings:
        return cls(
            rank=train_cfg.rank,
            alpha=train_cfg.alpha,
            target_modules=tuple(train_cfg.target_modules),
            dropout=train_cfg.dropout,
            num_layers=train_cfg.num_layers,
            max_seq_length=train_cfg.max_seq_length,
            optimizer=train_cfg.optimizer,
            mask_prompt=train_cfg.mask_prompt,
        )

    def lora_parameters(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "scale": self.scale,
            "dropout": self.dropout,
            "keys": self.keys,
        }

    def record(self) -> dict[str, Any]:
        """What metadata.json stores about these settings."""
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "scale": self.scale,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "lora_keys": self.keys,
            "num_layers": self.num_layers,
            "max_seq_length": self.max_seq_length,
            "optimizer": self.optimizer,
            "mask_prompt": self.mask_prompt,
        }


def write_mlx_config(settings: LoraSettings, path: Path) -> Path:
    """Write the `--config` file mlx-lm reads LoRA parameters from.

    JSON is valid YAML, and mlx-lm loads this with yaml.SafeLoader, so we
    avoid a PyYAML dependency. mlx-lm does not merge nested dicts with its
    defaults, so `lora_parameters` must be complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lora_parameters": settings.lora_parameters()}, indent=2))
    return path


def check_adapter_config(settings: LoraSettings, adapter_dir: Path) -> list[str]:
    """Compare mlx-lm's own adapter_config.json with what we asked for.

    Returns a list of human-readable mismatches (empty when they agree).
    """
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        return [f"{cfg_path} not found; mlx-lm did not record its settings"]
    actual = json.loads(cfg_path.read_text())
    lp = actual.get("lora_parameters") or {}
    problems: list[str] = []

    def _cmp(name: str, got: Any, want: Any) -> None:
        if isinstance(want, float) and isinstance(got, (int, float)):
            if abs(float(got) - want) > 1e-9:
                problems.append(f"{name}: mlx-lm used {got!r}, config asked for {want!r}")
        elif got != want:
            problems.append(f"{name}: mlx-lm used {got!r}, config asked for {want!r}")

    _cmp("lora_parameters.rank", lp.get("rank"), settings.rank)
    _cmp("lora_parameters.scale", lp.get("scale"), settings.scale)
    _cmp("lora_parameters.dropout", lp.get("dropout"), settings.dropout)
    _cmp("lora_parameters.keys", sorted(lp.get("keys") or []), sorted(settings.keys))
    _cmp("num_layers", actual.get("num_layers"), settings.num_layers)
    _cmp("max_seq_length", actual.get("max_seq_length"), settings.max_seq_length)
    _cmp("optimizer", actual.get("optimizer"), settings.optimizer)
    _cmp("mask_prompt", bool(actual.get("mask_prompt")), settings.mask_prompt)
    return problems


def build_train_argv(
    *,
    base_model: str,
    data_dir: Path,
    adapter_dir: Path,
    settings: LoraSettings,
    config_path: Path,
    iters: int,
    batch_size: int,
    learning_rate: float,
) -> list[str]:
    argv = [
        sys.executable, "-m", "mlx_lm.lora",
        "--train",
        "--model", base_model,
        "--data", str(data_dir),
        "--adapter-path", str(adapter_dir),
        # rank / scale / dropout / keys live only in this file.
        "--config", str(config_path),
        "--iters", str(iters),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate),
        "--optimizer", settings.optimizer,
        # LoRA on the top N transformer blocks (8 by default). Standard
        # for stylistic fine-tunes; halves trainable parameters vs 16.
        "--num-layers", str(settings.num_layers),
        # Cap sequence length. Our SFT pairs are first-person dog stories
        # of ~300-800 tokens; mlx-lm's default of 2048 wastes memory on
        # right-padding and dominates per-iter latency on 8B-4bit.
        "--max-seq-length", str(settings.max_seq_length),
        # Note: --grad-checkpoint was previously here but removed after
        # observing peak memory of ~9.7 GB on 32 GB unified memory in
        # the v8 training run (well under budget). Rollback signal: any
        # future OOM during train means add it back.
    ]
    if settings.mask_prompt:
        argv.append("--mask-prompt")
    return argv


def train(
    *,
    base_model: str,
    train_data: Path,
    valid_data: Path,
    adapter_dir: Path,
    settings: LoraSettings,
    iters: int = 1000,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
) -> subprocess.CompletedProcess[str]:
    """Invoke mlx_lm.lora as a subprocess.

    mlx-lm expects a directory containing train.jsonl + valid.jsonl. We
    arrange this by ensuring `train_data.parent == valid_data.parent`.
    The mlx-lm config file is written into `adapter_dir` so it stays
    next to the adapter it produced.
    """
    data_dir = train_data.parent
    if valid_data.parent != data_dir:
        shutil.copy(valid_data, data_dir / "valid.jsonl")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_mlx_config(settings, adapter_dir / MLX_CONFIG_NAME)
    argv = build_train_argv(
        base_model=base_model, data_dir=data_dir, adapter_dir=adapter_dir,
        settings=settings, config_path=config_path,
        iters=iters, batch_size=batch_size, learning_rate=learning_rate,
    )
    # Tee mlx-lm's stdout to two places:
    #   1. The parent terminal — so the user sees per-iter progress live
    #   2. `<adapter_dir>/train.log` — so `train-inspect` can parse the
    #      training history after the fact (validation-loss series,
    #      throughput, peak memory, overfit verdict)
    # Capturing into a buffer is NOT used (would hide a multi-hour run
    # behind a silent block).
    log_path = adapter_dir / "train.log"
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        rc = proc.wait()
    return subprocess.CompletedProcess(args=argv, returncode=rc)
