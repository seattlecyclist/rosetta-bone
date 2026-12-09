"""The LoRA trainer as a fal serverless app (`train --remote --backend fal`).

Runs the same `_train()` from train.py that the RunPod/Northflank image
runs, on a fal H100, with fal's own file storage for the handoff instead
of R2:

    client uploads train.jsonl / valid.jsonl to fal storage  -> URLs
    client submits {train_url, valid_url, base_model, hyperparams}
    this app downloads them, trains, tars the PEFT adapter + train.log,
    uploads the tar to fal storage and returns its URL
    client downloads it and converts it to mlx-lm format (convert.py)

Deploy once (needs fal Serverless access on the account, FAL_KEY set,
and an HF_TOKEN secret with Llama 3.1 access):

    fal secrets set HF_TOKEN=<token>
    fal deploy docker/runpod-trainer/fal_app.py::RbTrainer

The deploy prints the endpoint id, `<fal-user>/rb-trainer`; put it in
`train.remote.fal.app_id` (or export FAL_TRAINER_APP).

Cost guard rails: one runner at most, no automatic retries (a retried
training request would bill a second run), a hard request timeout, and
a short keep-alive so the H100 is released soon after the run.
"""

from __future__ import annotations

from typing import Any

import fal
from fal.toolkit import File
from pydantic import BaseModel, Field


class TrainInput(BaseModel):
    train_url: str = Field(description="URL of train.jsonl (chat-format rows)")
    valid_url: str = Field(description="URL of valid.jsonl")
    base_model: str = Field(description="HF repo id of the base model")
    hyperparams: dict[str, Any] = Field(description="Same keys as HYPERPARAMS_JSON")


class TrainOutput(BaseModel):
    adapter: File  # adapter.tar.gz: adapter_model.safetensors, adapter_config.json, train.log
    duration_seconds: float
    log_tail: str


class RbTrainer(fal.App, name="rb-trainer"):
    machine_type = "GPU-H100"
    app_auth = "private"
    # train.py is shipped next to this file and imported on the runner.
    app_files = ["train.py"]  # noqa: RUF012
    # Same libraries the RunPod image pins (docker/runpod-trainer/Dockerfile),
    # minus boto3/trl/bitsandbytes which this path does not use. torch is
    # 2.5.1 rather than the image's 2.4.0 so the runner works on Python 3.13.
    requirements = [  # noqa: RUF012
        "torch==2.5.1",
        "transformers==4.46.3",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "datasets==3.1.0",
        "safetensors==0.4.5",
        "hf-transfer==0.1.8",
        "httpx>=0.27",
    ]
    secrets = ["HF_TOKEN"]  # noqa: RUF012
    request_timeout = 7200  # hard cap: 2 h of H100
    startup_timeout = 1200
    skip_retry_conditions = ["timeout", "server_error", "connection_error"]  # noqa: RUF012
    keep_alive = 30
    min_concurrency = 0
    max_concurrency = 1
    max_multiplexing = 1

    def setup(self) -> None:
        import os

        # Cache the base model on fal's persistent /data volume so later
        # runs skip the 16 GB download.
        os.environ.setdefault("HF_HOME", "/data/.cache/huggingface")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    @fal.endpoint("/")
    def train(self, req: TrainInput) -> TrainOutput:
        import json
        import shutil
        import sys
        import tarfile
        import tempfile
        import time
        from pathlib import Path

        import httpx
        import train as trainer  # train.py, shipped via app_files

        work = Path(tempfile.mkdtemp(prefix="rb-train-"))
        data_dir, out_dir = work / "data", work / "out"
        data_dir.mkdir()
        trainer.DATA_DIR, trainer.OUT_DIR = data_dir, out_dir

        for name, url in (("train.jsonl", req.train_url), ("valid.jsonl", req.valid_url)):
            with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with (data_dir / name).open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)

        # train.py's tee replaces sys.stdout/sys.stderr; put them back
        # afterwards because the runner process outlives the request.
        saved = sys.stdout, sys.stderr
        trainer._setup_logging()
        try:
            print(f"[setup] fal runner, base_model={req.base_model}", flush=True)
            started = time.monotonic()
            trainer._train(req.hyperparams, req.base_model)
            duration = time.monotonic() - started
            (out_dir / "trainer_info.json").write_text(json.dumps({
                "image_tag": "fal:rb-trainer",
                "base_model": req.base_model,
                "hyperparams": req.hyperparams,
                "duration_seconds": round(duration, 2),
            }, indent=2))
        finally:
            sys.stdout.flush()
            sys.stdout, sys.stderr = saved

        tar_path = work / "adapter.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            for p in sorted(out_dir.iterdir()):
                if p.is_file():
                    tar.add(p, arcname=p.name)
        log = (out_dir / "train.log").read_text(errors="replace")
        adapter = File.from_path(tar_path, content_type="application/gzip")
        shutil.rmtree(work, ignore_errors=True)
        return TrainOutput(
            adapter=adapter,
            duration_seconds=round(duration, 2),
            log_tail=log[-4000:],
        )
