"""/evals/run limits concurrent runs, keeps a bounded history, and hides exception text."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routers import evals as evals_module
from src.api.routers.evals import RunEvalRequest


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    evals_module._run_status.clear()
    evals_module._run_results.clear()
    monkeypatch.setattr(evals_module, "MAX_ACTIVE_RUNS", 2, raising=False)
    monkeypatch.setattr(evals_module, "MAX_STORED_RUNS", 5, raising=False)
    yield
    evals_module._run_status.clear()
    evals_module._run_results.clear()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(evals_module.router, prefix="/evals")
    return TestClient(app)


@pytest.fixture
def task():
    # The background task would call real model APIs; only request handling is under test.
    with patch.object(evals_module, "_run_eval_task", AsyncMock()) as t:
        yield t


@pytest.mark.parametrize("status", ["pending", "running"])
def test_a_run_is_refused_with_429_when_the_active_limit_is_reached(client, task, status):
    evals_module._run_status.update({"a": status, "b": "running"})
    resp = client.post("/evals/run", json={})
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "30"
    assert set(evals_module._run_status) == {"a", "b"}     # no id was reserved
    task.assert_not_awaited()


def test_finished_runs_do_not_count_as_active(client, task):
    evals_module._run_status.update({"a": "completed", "b": "failed: x", "c": "completed", "d": "running"})
    resp = client.post("/evals/run", json={})
    assert resp.status_code == 200
    assert evals_module._run_status[resp.json()["run_id"]] == "pending"


def test_requests_fill_the_limit_then_are_refused(client, task):
    # the patched task never finishes the run, so each accepted run stays pending
    assert client.post("/evals/run", json={}).status_code == 200
    assert client.post("/evals/run", json={}).status_code == 200
    assert client.post("/evals/run", json={}).status_code == 429


def test_a_slot_frees_up_when_a_run_finishes(client, task):
    first = client.post("/evals/run", json={}).json()["run_id"]
    client.post("/evals/run", json={})
    assert client.post("/evals/run", json={}).status_code == 429
    evals_module._run_status[first] = "completed"
    assert client.post("/evals/run", json={}).status_code == 200


def test_oldest_finished_runs_and_their_results_are_evicted(client, task):
    for i in range(7):
        evals_module._run_status[f"old{i}"] = "completed" if i % 2 == 0 else "failed: x"
        evals_module._run_results[f"old{i}"] = {"big": "x" * 1000}
    run_id = client.post("/evals/run", json={}).json()["run_id"]
    # cap is 5: the new run plus the four newest finished ones are kept
    assert list(evals_module._run_status) == ["old3", "old4", "old5", "old6", run_id]
    assert set(evals_module._run_results) == {"old3", "old4", "old5", "old6"}


def test_active_runs_are_never_evicted(client, task, monkeypatch):
    monkeypatch.setattr(evals_module, "MAX_ACTIVE_RUNS", 10, raising=False)
    monkeypatch.setattr(evals_module, "MAX_STORED_RUNS", 2, raising=False)
    for i in range(3):
        evals_module._run_status[f"live{i}"] = "running"
    evals_module._run_status["done"] = "completed"
    client.post("/evals/run", json={})
    assert {"live0", "live1", "live2"} <= set(evals_module._run_status)
    assert "done" not in evals_module._run_status


def test_a_failed_run_does_not_leak_the_exception_text(client):
    orch = MagicMock()
    orch.run = AsyncMock(side_effect=RuntimeError("401 from https://openrouter.ai key=sk-secret-123"))
    orch.close = AsyncMock()
    evals_module._run_status["r9"] = "pending"
    with patch("src.api.routers.evals.EvalOrchestrator", return_value=orch):
        asyncio.run(evals_module._run_eval_task("r9", RunEvalRequest()))
    for path in ("/evals/status/r9", "/evals/results/r9", "/evals/runs"):
        resp = client.get(path)
        assert "sk-secret-123" not in resp.text and "openrouter" not in resp.text
    assert client.get("/evals/status/r9").json()["status"].startswith("failed")
    assert client.get("/evals/results/r9").status_code == 500
