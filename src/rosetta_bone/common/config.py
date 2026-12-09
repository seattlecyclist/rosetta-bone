"""TOML config loader. Single source of truth for paths + hyperparameters."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    data_dir: Path
    raw_dir: Path
    chunks_dir: Path
    embeddings_dir: Path
    sft_dir: Path
    adapter_dir: Path


@dataclass(frozen=True)
class Retrieval:
    embedding_model: str
    similarity_threshold: float


@dataclass(frozen=True)
class Sft:
    model: str
    max_requests_per_run: int
    requests_per_minute: int
    batch_size_max: int


@dataclass(frozen=True)
class NorthflankTrain:
    """`[train.remote.northflank]`: where the trainer runs on Northflank.

    `gpu_type` uses Northflank's ids (a100-40, a100-80, h100-80, l4-24,
    rtx_pro_6000-96, ...); the deployment plan is derived from it unless
    `deployment_plan` is set. `credentials` is the id of saved registry
    credentials, needed only if the trainer image is private.
    """

    project_id: str
    gpu_type: str = "a100-80"
    gpu_count: int = 1
    job_id: str = "rb-trainer"
    deployment_plan: str | None = None
    credentials: str | None = None
    ephemeral_storage_mb: int = 61440


@dataclass(frozen=True)
class FalTrain:
    """`[train.remote.fal]`: the trainer deployed as a fal serverless app.

    `app_id` is the endpoint `fal deploy` prints, `<fal-user>/rb-trainer`;
    FAL_TRAINER_APP overrides it. `timeout_seconds` is how long the client
    waits for one run before cancelling it (the app itself stops at 2 h).
    """

    app_id: str = "<fal-user>/rb-trainer"
    timeout_seconds: int = 3600
    gpu_type: str = "H100"


@dataclass(frozen=True)
class RemoteTrain:
    base_model: str
    image: str
    gpu_type: str
    bucket: str
    endpoint_url: str
    pod_timeout_seconds: int
    backend: str = "runpod"  # "runpod", "northflank" or "fal"
    northflank: NorthflankTrain | None = None
    fal: FalTrain | None = None


@dataclass(frozen=True)
class Train:
    base_model: str
    rank: int
    alpha: float
    iters: int
    batch_size: int
    learning_rate: float
    target_modules: tuple[str, ...]
    # Passed to mlx-lm since rm-train-config. Defaults match what every
    # adapter up to v11 was actually trained with, so an older config
    # file without these keys keeps behaving the same.
    dropout: float = 0.0
    num_layers: int = 8
    max_seq_length: int = 1024
    optimizer: str = "adam"
    mask_prompt: bool = False
    remote: RemoteTrain | None = None


@dataclass(frozen=True)
class Infer:
    temperature: float
    top_p: float
    max_tokens: int
    repetition_penalty: float


@dataclass(frozen=True)
class Persona:
    module: str = "rosetta_bone.storyteller.sft.persona"


@dataclass(frozen=True)
class Config:
    paths: Paths
    retrieval: Retrieval
    sft: Sft
    train: Train
    infer: Infer
    persona: Persona


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text())
    train_raw = {**raw["train"]}
    remote_raw = train_raw.pop("remote", None)
    remote = None
    if remote_raw:
        remote_raw = {**remote_raw}
        nf_raw = remote_raw.pop("northflank", None)
        fal_raw = remote_raw.pop("fal", None)
        remote = RemoteTrain(
            **remote_raw,
            northflank=NorthflankTrain(**nf_raw) if nf_raw else None,
            fal=FalTrain(**fal_raw) if fal_raw is not None else None,
        )
    return Config(
        paths=Paths(**{k: Path(v) for k, v in raw["paths"].items()}),
        retrieval=Retrieval(**raw["retrieval"]),
        sft=Sft(**raw["sft"]),
        train=Train(
            **{**train_raw, "target_modules": tuple(train_raw["target_modules"])},
            remote=remote,
        ),
        infer=Infer(**raw["infer"]),
        persona=Persona(**raw.get("persona", {})),
    )
