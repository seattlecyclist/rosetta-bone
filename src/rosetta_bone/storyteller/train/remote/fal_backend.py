"""Run the trainer as a fal serverless request (`train --remote --backend fal`).

The trainer is deployed once as a fal app (docker/runpod-trainer/fal_app.py).
One training run is one queued request to it:

    upload train.jsonl + valid.jsonl to fal storage (fal_client.upload_file)
    submit {train_url, valid_url, base_model, hyperparams} to the app's queue
    poll the request, printing new log lines, until it completes
    download the returned adapter.tar.gz and unpack it

No R2 bucket is involved. Auth is FAL_KEY (read by fal_client itself).
Uploaded files get unguessable public URLs on fal's CDN.
"""

from __future__ import annotations

import os
import tarfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from rosetta_bone.common.config import FalTrain


class FalError(RuntimeError):
    """Raised for missing setup and failed, cancelled or timed-out fal runs."""


class _Handle(Protocol):
    request_id: str

    def status(self, *, with_logs: bool = False) -> Any: ...
    def get(self) -> Any: ...
    def cancel(self) -> None: ...


class FalClientProtocol(Protocol):
    """The slice of fal_client.SyncClient this backend uses."""

    def upload_file(self, path: os.PathLike) -> str: ...
    def submit(
        self, application: str, arguments: Any, *, headers: dict[str, str] = ...,
    ) -> _Handle: ...


@dataclass(frozen=True)
class FalRun:
    request_id: str
    seconds: float
    adapter_url: str
    duration_seconds: float | None


def resolve_app_id(cfg: FalTrain) -> str:
    app_id = os.environ.get("FAL_TRAINER_APP") or cfg.app_id
    if not app_id or app_id.startswith("<"):
        raise FalError(
            "set train.remote.fal.app_id (or FAL_TRAINER_APP) to the endpoint "
            "`fal deploy docker/runpod-trainer/fal_app.py::RbTrainer` printed, "
            "e.g. your-fal-user/rb-trainer",
        )
    return app_id


class FalTrainer:
    def __init__(
        self,
        cfg: FalTrain,
        *,
        client: FalClientProtocol | None = None,
        http: httpx.Client | None = None,
        log: Callable[[str], None] = print,
        poll_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.app_id = resolve_app_id(cfg)
        if client is None:
            if not os.environ.get("FAL_KEY"):
                raise FalError(
                    "FAL_KEY must be set to use the fal backend. "
                    "On the Mac: export FAL_KEY=$(fai-key)",
                )
            try:
                import fal_client
            except ImportError as e:  # pragma: no cover - depends on the extra
                raise FalError(
                    "fal-client is not installed; run `uv sync --extra fal`",
                ) from e
            client = fal_client.SyncClient()
        self._client = client
        self._http = http or httpx.Client(timeout=300.0, follow_redirects=True)
        self._log = log
        self._poll = poll_seconds
        self._clock = clock
        self._sleep = sleep

    def run(
        self,
        *,
        train_path: Path,
        valid_path: Path,
        base_model: str,
        hyperparams: dict[str, Any],
        timeout_seconds: int | None = None,
    ) -> FalRun:
        timeout = timeout_seconds or self.cfg.timeout_seconds
        train_url = self._client.upload_file(train_path)
        valid_url = self._client.upload_file(valid_path)
        self._log(f"[fal] uploaded dataset; submitting to {self.app_id}")
        handle = self._client.submit(
            self.app_id,
            arguments={
                "train_url": train_url,
                "valid_url": valid_url,
                "base_model": base_model,
                "hyperparams": hyperparams,
            },
            # A retried training request would bill a second run.
            headers={"X-Fal-No-Retry": "1"},
        )
        self._log(f"[fal] request {handle.request_id} queued")
        started = self._clock()
        seen = 0
        try:
            while True:
                status = handle.status(with_logs=True)
                logs = getattr(status, "logs", None) or []
                for entry in logs[seen:]:
                    msg = entry.get("message", "") if isinstance(entry, dict) else str(entry)
                    self._log(f"[fal] {msg.rstrip()}")
                seen = max(seen, len(logs))
                kind = type(status).__name__
                if kind == "Completed":
                    error = getattr(status, "error", None)
                    if error:
                        raise FalError(f"fal request {handle.request_id} failed: {error}")
                    break
                if self._clock() - started > timeout:
                    raise FalError(
                        f"fal request {handle.request_id} still {kind} after {timeout}s; "
                        "cancelled it",
                    )
                self._sleep(self._poll)
        except BaseException:
            self._cancel(handle)
            raise
        seconds = self._clock() - started
        result = handle.get()
        try:
            url = result["adapter"]["url"]
        except (KeyError, TypeError) as e:
            raise FalError(
                f"fal request {handle.request_id} returned no adapter: {result!r}",
            ) from e
        return FalRun(
            request_id=handle.request_id,
            seconds=seconds,
            adapter_url=url,
            duration_seconds=result.get("duration_seconds"),
        )

    def _cancel(self, handle: _Handle) -> None:
        try:
            handle.cancel()
        except Exception as e:  # best effort; the app's own timeout still applies
            self._log(f"[fal] could not cancel {handle.request_id}: {e}")

    def download_adapter(self, url: str, dest: Path) -> int:
        """Download adapter.tar.gz and unpack its plain files into dest."""
        dest.mkdir(parents=True, exist_ok=True)
        tar_path = dest / "adapter.tar.gz"
        with self._http.stream("GET", url) as r:
            r.raise_for_status()
            with tar_path.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        n = 0
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if not member.isfile() or not name or name != member.name:
                    continue  # only flat regular files; no paths, links or dirs
                src = tar.extractfile(member)
                if src is None:
                    continue
                (dest / name).write_bytes(src.read())
                n += 1
        tar_path.unlink()
        return n
