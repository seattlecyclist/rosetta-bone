"""Run the trainer image as a Northflank GPU job.

Same lifecycle surface as `RunPodClient` (launch, wait, terminate) so the
orchestrator can drive either backend. Northflank models this as a
long-lived *job* (created once, reused) plus one *run* per training
attempt; each run carries its own env, image and GPU settings, so a
changed image tag or GPU type never needs the job edited by hand.

API used (all under https://api.northflank.com/v1/projects/{project}):
    GET    /jobs/{job}                 does the job exist?
    POST   /jobs                       create it (manual, external image)
    POST   /jobs/{job}/runs            start a run with env + GPU overrides
    GET    /jobs/{job}/runs/{run}      poll: status SUCCESS | RUNNING | FAILED
    DELETE /jobs/{job}/runs/{run}      abort

Auth is a bearer token from NORTHFLANK_API_TOKEN. Northflank does not
report a container exit code, so ExitStatus.exit_code is 0 for SUCCESS
and 1 for FAILED.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any

import httpx

from rosetta_bone.common.config import NorthflankTrain
from rosetta_bone.storyteller.train.remote.runpod_client import ExitStatus, PodHandle

API_BASE = "https://api.northflank.com"


class NorthflankError(RuntimeError):
    """Raised for Northflank API failures and failed or timed-out runs."""


def deployment_plan_for(gpu_type: str, gpu_count: int) -> str:
    """Northflank's GPU plan id: nf-gpu-<type>-<count>g, underscores as hyphens."""
    return f"nf-gpu-{gpu_type.replace('_', '-')}-{gpu_count}g"


class NorthflankClient:
    """Job/run lifecycle for one-shot training on Northflank."""

    def __init__(
        self,
        cfg: NorthflankTrain,
        *,
        api_token: str | None = None,
        http: httpx.Client | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        token = api_token or os.environ.get("NORTHFLANK_API_TOKEN")
        if not token:
            raise NorthflankError(
                "NORTHFLANK_API_TOKEN must be set to use the Northflank backend. "
                "On the Mac: export NORTHFLANK_API_TOKEN=$(northflank-personal-key)",
            )
        if not cfg.project_id or cfg.project_id.startswith("<"):
            raise NorthflankError(
                "set project_id in [train.remote.northflank] to your Northflank project id",
            )
        self.cfg = cfg
        self._timeout_seconds = timeout_seconds
        self._http = http or httpx.Client(base_url=API_BASE, timeout=30.0)
        self._http.headers["Authorization"] = f"Bearer {token}"
        self._plan = cfg.deployment_plan or deployment_plan_for(cfg.gpu_type, cfg.gpu_count)

    # -- helpers ---------------------------------------------------------

    def _path(self, suffix: str) -> str:
        return f"/v1/projects/{self.cfg.project_id}{suffix}"

    def _request(self, method: str, suffix: str, **kw: Any) -> httpx.Response:
        resp = self._http.request(method, self._path(suffix), **kw)
        if resp.status_code >= 400 and resp.status_code != 404:
            raise NorthflankError(
                f"Northflank {method} {suffix} failed: {resp.status_code} {resp.text[:500]}",
            )
        return resp

    def _gpu(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "configuration": {"gpuType": self.cfg.gpu_type, "gpuCount": self.cfg.gpu_count},
        }

    def _external(self, image: str) -> dict[str, Any]:
        ext: dict[str, Any] = {"imagePath": image}
        if self.cfg.credentials:
            ext["credentials"] = self.cfg.credentials
        return ext

    # -- lifecycle -------------------------------------------------------

    def ensure_job(self, image: str) -> None:
        """Create the manual job on first use; later runs reuse it."""
        resp = self._request("GET", f"/jobs/{self.cfg.job_id}")
        if resp.status_code != 404:
            return
        settings: dict[str, Any] = {"backoffLimit": 0, "runOnSourceChange": "never"}
        if self._timeout_seconds:
            settings["activeDeadlineSeconds"] = self._timeout_seconds
        body = {
            "name": self.cfg.job_id,
            "billing": {"deploymentPlan": self._plan, "gpu": self._gpu()},
            "deployment": {"external": self._external(image), "gpu": self._gpu()},
            "settings": settings,
        }
        created = self._request("POST", "/jobs", json=body)
        if created.status_code == 404:
            raise NorthflankError(
                f"project {self.cfg.project_id!r} not found (or the token can't see it)",
            )
        job_id = (created.json().get("data") or {}).get("id")
        if job_id and job_id != self.cfg.job_id:
            raise NorthflankError(
                f"Northflank created job id {job_id!r}, expected {self.cfg.job_id!r}; "
                f"set job_id = {job_id!r} in [train.remote.northflank]",
            )

    def launch_pod(
        self, *, name: str, image: str, gpu_type: str, env: dict[str, str],
    ) -> PodHandle:
        """Start one run. `gpu_type` is ignored: the Northflank GPU comes from config."""
        del gpu_type
        self.ensure_job(image)
        body = {
            "runtimeEnvironment": env,
            "billing": {"deploymentPlan": self._plan},
            "deployment": {
                "external": self._external(image),
                "gpu": self._gpu(),
                "storage": {
                    "ephemeralStorage": {"storageSize": self.cfg.ephemeral_storage_mb},
                },
            },
        }
        resp = self._request("POST", f"/jobs/{self.cfg.job_id}/runs", json=body)
        if resp.status_code == 404:
            raise NorthflankError(f"job {self.cfg.job_id!r} vanished before the run started")
        run_id = (resp.json().get("data") or {}).get("id")
        if not run_id:
            raise NorthflankError(f"run start returned no id: {resp.text[:500]}")
        return PodHandle(pod_id=run_id, name=name)

    def wait_for_completion(
        self,
        handle: PodHandle,
        *,
        timeout_seconds: int,
        poll_interval_seconds: float = 15.0,
    ) -> ExitStatus:
        """Poll until the run concludes; abort and raise on timeout."""
        started = time.monotonic()
        status = ""
        while True:
            resp = self._request("GET", f"/jobs/{self.cfg.job_id}/runs/{handle.pod_id}")
            data = (resp.json().get("data") or {}) if resp.status_code != 404 else {}
            status = str(data.get("status") or "").upper()
            if data.get("concluded") or status in ("SUCCESS", "FAILED"):
                ok = status == "SUCCESS" or (data.get("succeeded") == 1 and status != "FAILED")
                return ExitStatus(
                    pod_id=handle.pod_id,
                    status=status or "CONCLUDED",
                    exit_code=0 if ok else 1,
                    runtime_seconds=time.monotonic() - started,
                )
            if time.monotonic() - started > timeout_seconds:
                self.terminate(handle)
                raise NorthflankError(
                    f"run {handle.pod_id} did not finish within {timeout_seconds}s "
                    f"(last status: {status or 'UNKNOWN'})",
                )
            time.sleep(poll_interval_seconds)

    def terminate(self, handle: PodHandle) -> None:
        """Best-effort abort. A finished or missing run is not an error."""
        with contextlib.suppress(Exception):
            self._http.request(
                "DELETE", self._path(f"/jobs/{self.cfg.job_id}/runs/{handle.pod_id}"),
            )
