"""NorthflankClient against a fake Northflank API (httpx.MockTransport)."""

from __future__ import annotations

import json

import httpx
import pytest

from rosetta_bone.common.config import NorthflankTrain
from rosetta_bone.storyteller.train.remote.northflank_client import (
    API_BASE,
    NorthflankClient,
    NorthflankError,
    deployment_plan_for,
)
from rosetta_bone.storyteller.train.remote.runpod_client import PodHandle

CFG = NorthflankTrain(project_id="proj", gpu_type="a100-80")
IMAGE = "ghcr.io/x/trainer:1"


class FakeApi:
    def __init__(self, *, job_exists: bool = True, statuses: list[str] | None = None) -> None:
        self.job_exists = job_exists
        self.statuses = list(statuses or ["RUNNING", "SUCCESS"])
        self.requests: list[tuple[str, str, dict | None]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.requests.append((request.method, path, body))
        assert request.headers["Authorization"] == "Bearer tok"
        if request.method == "GET" and path == "/v1/projects/proj/jobs/rb-trainer":
            if not self.job_exists:
                return httpx.Response(404, json={"error": {"status": 404}})
            return httpx.Response(200, json={"data": {"id": "rb-trainer"}})
        if request.method == "POST" and path == "/v1/projects/proj/jobs":
            self.job_exists = True
            return httpx.Response(200, json={"data": {"id": body["name"]}})
        if request.method == "POST" and path == "/v1/projects/proj/jobs/rb-trainer/runs":
            return httpx.Response(200, json={"data": {"id": "run-1", "runName": "r"}})
        if request.method == "GET" and path.endswith("/runs/run-1"):
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return httpx.Response(200, json={"data": {
                "id": "run-1", "status": status,
                "concluded": status != "RUNNING",
                "succeeded": int(status == "SUCCESS"), "failed": int(status == "FAILED"),
            }})
        if request.method == "DELETE" and path.endswith("/runs/run-1"):
            return httpx.Response(200, json={})
        return httpx.Response(500, text=f"unexpected {request.method} {path}")


def _client(api: FakeApi, cfg: NorthflankTrain = CFG) -> NorthflankClient:
    http = httpx.Client(base_url=API_BASE, transport=httpx.MockTransport(api.handler))
    return NorthflankClient(cfg, api_token="tok", http=http, timeout_seconds=1800)


def test_plan_id_derivation():
    assert deployment_plan_for("h100-80", 1) == "nf-gpu-h100-80-1g"
    assert deployment_plan_for("rtx_pro_6000-96", 2) == "nf-gpu-rtx-pro-6000-96-2g"


def test_requires_token(monkeypatch):
    monkeypatch.delenv("NORTHFLANK_API_TOKEN", raising=False)
    with pytest.raises(NorthflankError, match="NORTHFLANK_API_TOKEN"):
        NorthflankClient(CFG)


def test_rejects_placeholder_project():
    with pytest.raises(NorthflankError, match="project_id"):
        NorthflankClient(NorthflankTrain(project_id="<northflank-project-id>"), api_token="t")


def test_launch_reuses_existing_job_and_sends_env_and_gpu():
    api = FakeApi(job_exists=True)
    handle = _client(api).launch_pod(name="n", image=IMAGE, gpu_type="ignored", env={"A_B": "1"})
    assert handle == PodHandle(pod_id="run-1", name="n")
    methods = [(m, p) for m, p, _ in api.requests]
    assert ("POST", "/v1/projects/proj/jobs") not in methods
    _, _, run_body = api.requests[-1]
    assert run_body["runtimeEnvironment"] == {"A_B": "1"}
    assert run_body["billing"]["deploymentPlan"] == "nf-gpu-a100-80-1g"
    dep = run_body["deployment"]
    assert dep["external"] == {"imagePath": IMAGE}
    assert dep["gpu"]["configuration"] == {"gpuType": "a100-80", "gpuCount": 1}
    assert dep["storage"]["ephemeralStorage"]["storageSize"] == 61440


def test_launch_creates_job_when_missing():
    api = FakeApi(job_exists=False)
    cfg = NorthflankTrain(project_id="proj", credentials="ghcr-creds")
    _client(api, cfg).launch_pod(name="n", image=IMAGE, gpu_type="x", env={})
    create = next(b for m, p, b in api.requests if m == "POST" and p.endswith("/jobs"))
    assert create["name"] == "rb-trainer"
    assert create["settings"]["backoffLimit"] == 0
    assert create["settings"]["activeDeadlineSeconds"] == 1800
    assert create["deployment"]["external"]["credentials"] == "ghcr-creds"
    assert create["billing"]["gpu"]["enabled"] is True


def test_wait_success_and_failure():
    api = FakeApi(statuses=["RUNNING", "SUCCESS"])
    c = _client(api)
    st = c.wait_for_completion(PodHandle("run-1", "n"), timeout_seconds=60,
                               poll_interval_seconds=0)
    assert (st.status, st.exit_code) == ("SUCCESS", 0)

    api = FakeApi(statuses=["FAILED"])
    st = _client(api).wait_for_completion(PodHandle("run-1", "n"), timeout_seconds=60,
                                          poll_interval_seconds=0)
    assert st.exit_code == 1


def test_wait_timeout_aborts_run():
    api = FakeApi(statuses=["RUNNING"])
    with pytest.raises(NorthflankError, match="did not finish"):
        _client(api).wait_for_completion(PodHandle("run-1", "n"), timeout_seconds=0,
                                         poll_interval_seconds=0)
    assert api.requests[-1][0] == "DELETE"


def test_api_error_is_raised_with_status():
    def boom(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")
    http = httpx.Client(base_url=API_BASE, transport=httpx.MockTransport(boom))
    c = NorthflankClient(CFG, api_token="tok", http=http)
    with pytest.raises(NorthflankError, match="403"):
        c.launch_pod(name="n", image=IMAGE, gpu_type="x", env={})
