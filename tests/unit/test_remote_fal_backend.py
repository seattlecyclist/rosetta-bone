"""FalTrainer against a fake fal_client and a fake CDN (httpx.MockTransport)."""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from rosetta_bone.common.config import FalTrain
from rosetta_bone.storyteller.train.remote.fal_backend import (
    FalError,
    FalTrainer,
    resolve_app_id,
)

CFG = FalTrain(app_id="me/rb-trainer", timeout_seconds=100)


@dataclass
class Queued:
    position: int = 0


@dataclass
class InProgress:
    logs: list | None = None


@dataclass
class Completed:
    logs: list | None = None
    metrics: dict = field(default_factory=dict)
    error: str | None = None


class FakeHandle:
    request_id = "req-1"

    def __init__(self, statuses: list, result: dict) -> None:
        self.statuses = statuses
        self.result = result
        self.cancelled = False

    def status(self, *, with_logs: bool = False):  # type: ignore[no-untyped-def]
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def get(self):  # type: ignore[no-untyped-def]
        return self.result

    def cancel(self) -> None:
        self.cancelled = True


class FakeFal:
    def __init__(self, handle: FakeHandle) -> None:
        self.handle = handle
        self.uploaded: list[str] = []
        self.submitted: list[tuple] = []

    def upload_file(self, path):  # type: ignore[no-untyped-def]
        self.uploaded.append(Path(path).name)
        return f"https://cdn/{Path(path).name}"

    def submit(self, application, arguments, *, headers=None):  # type: ignore[no-untyped-def]
        self.submitted.append((application, arguments, headers))
        return self.handle


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _trainer(fake: FakeFal, *, http: httpx.Client | None = None, logs: list | None = None):
    clock = Clock()
    return FalTrainer(
        CFG, client=fake, http=http, log=(logs.append if logs is not None else lambda _: None),
        poll_seconds=10, clock=clock, sleep=clock.sleep,
    )


def _files(tmp_path: Path) -> tuple[Path, Path]:
    t, v = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    t.write_text("{}\n")
    v.write_text("{}\n")
    return t, v


def test_run_uploads_submits_streams_logs_and_returns_url(tmp_path):
    handle = FakeHandle(
        [Queued(), InProgress(logs=[{"message": "loading"}]),
         Completed(logs=[{"message": "loading"}, {"message": "saved"}])],
        {"adapter": {"url": "https://cdn/adapter.tar.gz"}, "duration_seconds": 42.0},
    )
    fake = FakeFal(handle)
    logs: list[str] = []
    t, v = _files(tmp_path)
    run = _trainer(fake, logs=logs).run(
        train_path=t, valid_path=v, base_model="meta-llama/x", hyperparams={"iters": 20},
    )
    assert fake.uploaded == ["train.jsonl", "valid.jsonl"]
    app, args, headers = fake.submitted[0]
    assert app == "me/rb-trainer"
    assert args == {"train_url": "https://cdn/train.jsonl", "valid_url": "https://cdn/valid.jsonl",
                    "base_model": "meta-llama/x", "hyperparams": {"iters": 20}}
    assert headers == {"X-Fal-No-Retry": "1"}
    assert run.adapter_url == "https://cdn/adapter.tar.gz"
    assert run.duration_seconds == 42.0
    assert run.request_id == "req-1"
    assert [m for m in logs if m in ("[fal] loading", "[fal] saved")] == [
        "[fal] loading", "[fal] saved",
    ]


def test_failed_request_raises_and_cancels(tmp_path):
    handle = FakeHandle([Completed(error="CUDA OOM")], {})
    t, v = _files(tmp_path)
    with pytest.raises(FalError, match="CUDA OOM"):
        _trainer(FakeFal(handle)).run(train_path=t, valid_path=v, base_model="m",
                                      hyperparams={})
    assert handle.cancelled


def test_timeout_cancels_the_request(tmp_path):
    handle = FakeHandle([InProgress(logs=[])], {})
    t, v = _files(tmp_path)
    with pytest.raises(FalError, match="after 100s"):
        _trainer(FakeFal(handle)).run(train_path=t, valid_path=v, base_model="m",
                                      hyperparams={})
    assert handle.cancelled


def test_placeholder_app_id_is_rejected(monkeypatch):
    monkeypatch.delenv("FAL_TRAINER_APP", raising=False)
    with pytest.raises(FalError, match="app_id"):
        resolve_app_id(FalTrain())
    monkeypatch.setenv("FAL_TRAINER_APP", "you/rb-trainer")
    assert resolve_app_id(FalTrain()) == "you/rb-trainer"


def test_missing_fal_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("FAL_KEY", raising=False)
    with pytest.raises(FalError, match="FAL_KEY"):
        FalTrainer(CFG)


def _tar(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_download_unpacks_flat_files_only(tmp_path):
    body = _tar({"adapter_config.json": b"{}", "adapter_model.safetensors": b"xx",
                 "../evil": b"no", "sub/x": b"no"})
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    trainer = _trainer(FakeFal(FakeHandle([Completed()], {})), http=http)
    n = trainer.download_adapter("https://cdn/a.tgz", tmp_path / "peft")
    assert n == 2
    assert sorted(p.name for p in (tmp_path / "peft").iterdir()) == [
        "adapter_config.json", "adapter_model.safetensors",
    ]
    assert not (tmp_path / "evil").exists()
