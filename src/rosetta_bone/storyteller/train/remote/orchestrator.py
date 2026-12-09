"""Top-level orchestrator for `train --remote`.

Sequences the four stages:
    R1. upload dataset to R2 (idempotent — checks first)
    R2. launch the trainer on RunPod (a pod) or Northflank (a GPU job run)
    R3. pod runs train.py; we poll and stream logs back at the end
    R4. download PEFT adapter from R2; convert to mlx-lm format

The fal backend skips R2 entirely: the dataset and the adapter travel
through fal's own file storage (see fal_backend.py), so there is no
content-addressed short-circuit for it.

If R2 already has the target adapter (content-addressed by data +
hyperparams + base model), we skip straight to R4. Re-running with
the same inputs is therefore free.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rosetta_bone.common.config import RemoteTrain
from rosetta_bone.storyteller.train.remote.convert import peft_to_mlx
from rosetta_bone.storyteller.train.remote.keys import (
    adapter_key,
    adapter_prefix,
    dataset_prefix,
)
from rosetta_bone.storyteller.train.remote.runpod_client import (
    PodHandle,
    RunPodClient,
)
from rosetta_bone.storyteller.train.remote.storage import S3Storage


class StorageProtocol(Protocol):
    """Subset of S3Storage that the orchestrator depends on (for mocking)."""

    def upload_dir(self, local: Path, prefix: str) -> int: ...
    def download_dir(self, prefix: str, local: Path) -> int: ...
    def exists(self, prefix: str) -> bool: ...


class RunPodProtocol(Protocol):
    """Subset of RunPodClient used by the orchestrator."""

    def launch_pod(
        self, *, name: str, image: str, gpu_type: str, env: dict[str, str],
    ) -> PodHandle: ...
    def wait_for_completion(
        self, handle: PodHandle, *, timeout_seconds: int,
    ) -> Any: ...
    def terminate(self, handle: PodHandle) -> None: ...


@dataclass(frozen=True)
class RemoteResult:
    """What `remote_train()` returns. Plumbed into the CLI's metadata.json."""

    adapter_dir: Path  # local dir containing adapters.safetensors + adapter_config.json
    adapter_key: str
    train_sha1: str
    valid_sha1: str
    pod_id: str
    gpu_type: str
    image: str
    pod_seconds: float
    short_circuit: bool  # true if we skipped training because the adapter already existed
    backend: str = "runpod"


def _sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(65536), b""):
            h.update(buf)
    return h.hexdigest()


def remote_train(
    *,
    remote_cfg: RemoteTrain,
    train_path: Path,
    valid_path: Path,
    adapter_dir: Path,
    hyperparams: dict[str, Any],
    storage: StorageProtocol | None = None,
    runpod_client: RunPodProtocol | None = None,
    backend: str | None = None,
    fal_trainer: Any | None = None,
) -> RemoteResult:
    """Run one LoRA fine-tune remotely and land the converted adapter locally.

    `backend` is "runpod" or "northflank" (default: `remote_cfg.backend`).
    `storage` and `runpod_client` (any launcher with the RunPodProtocol
    surface) are injected for tests. In production both default to
    instances configured from `remote_cfg` + env.
    """
    backend = (backend or remote_cfg.backend).lower()
    if backend not in ("runpod", "northflank", "fal"):
        raise ValueError(
            f"unknown remote backend {backend!r}; use runpod, northflank or fal",
        )
    if backend == "fal":
        return _remote_train_fal(
            remote_cfg=remote_cfg, train_path=train_path, valid_path=valid_path,
            adapter_dir=adapter_dir, hyperparams=hyperparams, fal_trainer=fal_trainer,
        )
    gpu_type = remote_cfg.gpu_type
    if backend == "northflank":
        if remote_cfg.northflank is None:
            raise ValueError(
                "backend 'northflank' needs a [train.remote.northflank] section "
                "with at least project_id",
            )
        gpu_type = remote_cfg.northflank.gpu_type
    storage = storage or S3Storage.from_env(
        bucket=remote_cfg.bucket, endpoint_url=remote_cfg.endpoint_url,
    )
    if runpod_client is None:
        if backend == "northflank":
            from rosetta_bone.storyteller.train.remote.northflank_client import (
                NorthflankClient,
            )
            assert remote_cfg.northflank is not None
            runpod_client = NorthflankClient(
                remote_cfg.northflank, timeout_seconds=remote_cfg.pod_timeout_seconds,
            )
        else:
            runpod_client = RunPodClient()

    train_sha = _sha1(train_path)
    valid_sha = _sha1(valid_path)
    key = adapter_key(
        train_sha1=train_sha, valid_sha1=valid_sha,
        base_model=remote_cfg.base_model, hyperparams=hyperparams,
    )
    ds_prefix = dataset_prefix(train_sha, valid_sha)
    ad_prefix = adapter_prefix(key) + "/peft"

    short_circuit = storage.exists(ad_prefix)
    pod_id = ""
    pod_seconds = 0.0

    if not short_circuit:
        if not storage.exists(ds_prefix):
            staging = Path(tempfile.mkdtemp(prefix="rb-remote-ds-"))
            try:
                (staging / "train.jsonl").write_bytes(train_path.read_bytes())
                (staging / "valid.jsonl").write_bytes(valid_path.read_bytes())
                storage.upload_dir(staging, ds_prefix)
            finally:
                _rmtree(staging)

        env = {
            "R2_ENDPOINT_URL": remote_cfg.endpoint_url,
            "R2_BUCKET": remote_cfg.bucket,
            "R2_ACCESS_KEY_ID": os.environ.get("R2_ACCESS_KEY_ID", ""),
            "R2_SECRET_ACCESS_KEY": os.environ.get("R2_SECRET_ACCESS_KEY", ""),
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            "BASE_MODEL": remote_cfg.base_model,
            "DATASET_PREFIX": ds_prefix,
            "ADAPTER_PREFIX": ad_prefix,
            "HYPERPARAMS_JSON": json.dumps(hyperparams, sort_keys=True),
            "MAX_TRAIN_SECONDS": str(remote_cfg.pod_timeout_seconds - 60),
        }

        handle = runpod_client.launch_pod(
            name=f"rb-train-{key}",
            image=remote_cfg.image,
            gpu_type=gpu_type,
            env=env,
        )
        started = time.monotonic()
        try:
            status = runpod_client.wait_for_completion(
                handle, timeout_seconds=remote_cfg.pod_timeout_seconds,
            )
        except Exception:
            runpod_client.terminate(handle)
            raise
        pod_seconds = time.monotonic() - started
        pod_id = handle.pod_id

        if status.exit_code not in (0, None):
            raise RuntimeError(
                f"remote training pod {pod_id} exited with code "
                f"{status.exit_code} (status={status.status}). "
                f"Check the run's logs on {backend}.",
            )

    # R4: pull the PEFT adapter and convert it to mlx-lm format in-place
    # under the versioned adapter dir. We download to a tempdir first so
    # that a conversion failure doesn't leave a half-populated
    # versioned_dir for `latest` to point at.
    with tempfile.TemporaryDirectory(prefix="rb-remote-peft-") as tmp_str:
        tmp = Path(tmp_str)
        n = storage.download_dir(ad_prefix, tmp)
        if n == 0:
            raise RuntimeError(
                f"adapter prefix {ad_prefix} is empty after pod exit",
            )
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_to_mlx(tmp, adapter_dir)
        # Copy the in-pod train.log over so `train-inspect` works.
        pod_log = tmp / "train.log"
        if pod_log.exists():
            (adapter_dir / "train.log").write_bytes(pod_log.read_bytes())

    return RemoteResult(
        adapter_dir=adapter_dir,
        adapter_key=key,
        train_sha1=train_sha,
        valid_sha1=valid_sha,
        pod_id=pod_id,
        gpu_type=gpu_type,
        image=remote_cfg.image,
        pod_seconds=pod_seconds,
        short_circuit=short_circuit,
        backend=backend,
    )


def _remote_train_fal(
    *,
    remote_cfg: RemoteTrain,
    train_path: Path,
    valid_path: Path,
    adapter_dir: Path,
    hyperparams: dict[str, Any],
    fal_trainer: Any | None,
) -> RemoteResult:
    from rosetta_bone.common.config import FalTrain
    from rosetta_bone.storyteller.train.remote.fal_backend import FalError, FalTrainer

    fal_cfg = remote_cfg.fal or FalTrain()
    trainer = fal_trainer or FalTrainer(fal_cfg)
    train_sha = _sha1(train_path)
    valid_sha = _sha1(valid_path)
    key = adapter_key(
        train_sha1=train_sha, valid_sha1=valid_sha,
        base_model=remote_cfg.base_model, hyperparams=hyperparams,
    )
    run = trainer.run(
        train_path=train_path, valid_path=valid_path,
        base_model=remote_cfg.base_model, hyperparams=hyperparams,
        timeout_seconds=fal_cfg.timeout_seconds,
    )
    with tempfile.TemporaryDirectory(prefix="rb-remote-peft-") as tmp_str:
        tmp = Path(tmp_str)
        if trainer.download_adapter(run.adapter_url, tmp) == 0:
            raise FalError(f"fal request {run.request_id} returned an empty adapter")
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_to_mlx(tmp, adapter_dir)
        for extra in ("train.log", "trainer_info.json"):
            if (tmp / extra).exists():
                (adapter_dir / extra).write_bytes((tmp / extra).read_bytes())
    return RemoteResult(
        adapter_dir=adapter_dir,
        adapter_key=key,
        train_sha1=train_sha,
        valid_sha1=valid_sha,
        pod_id=run.request_id,
        gpu_type=fal_cfg.gpu_type,
        image="fal:" + trainer.app_id,
        pod_seconds=run.seconds,
        short_circuit=False,
        backend="fal",
    )


def _rmtree(path: Path) -> None:
    import shutil
    shutil.rmtree(path, ignore_errors=True)
