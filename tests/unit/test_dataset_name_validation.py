"""Dataset names/versions are file-name parts: they must not reach outside datasets/."""
import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.routers import evals as evals_module
from src.api.routers.evals import MAX_MODELS_PER_RUN, RunEvalRequest
from src.evaluation import dataset_registry
from src.evaluation.dataset_registry import DatasetRegistry


@pytest.fixture
def outside_dataset(tmp_path, monkeypatch):
    """A dataset-shaped JSON file that sits OUTSIDE the datasets directory."""
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr(dataset_registry, "DATASETS_DIR", datasets)
    (tmp_path / "secret_v1.json").write_text(json.dumps({"prompts": [{"id": "x", "prompt": "p", "reference": "TOP SECRET"}]}))
    return tmp_path


def test_registry_refuses_to_load_outside_the_datasets_directory(outside_dataset):
    with pytest.raises(ValueError):
        DatasetRegistry().load("../secret", "v1")
    with pytest.raises(ValueError):
        DatasetRegistry().load("secret", "../datasets/../v1")
    with pytest.raises(ValueError):
        DatasetRegistry().load("..\\secret", "v1")


@pytest.mark.parametrize("name", ["a/b", "/etc/passwd", "..", "../x", "a b", "a\x00b", "", "x" * 65, ".hidden", "a\nb"])
def test_registry_rejects_bad_names(outside_dataset, name):
    with pytest.raises(ValueError):
        DatasetRegistry().load(name, "v1")
    with pytest.raises(ValueError):
        DatasetRegistry().load("mmlu_sample", name)


def test_registry_save_is_checked_too(outside_dataset):
    with pytest.raises(ValueError):
        DatasetRegistry()._save("../escape", "v1", {"prompts": []})
    assert not (outside_dataset / "escape_v1.json").exists()


@pytest.mark.parametrize("name,version", [("mmlu_sample", "v1"), ("reasoning", "v2.1"), ("my-set_3", "2024-01")])
def test_normal_names_still_load_builtins_or_report_missing(outside_dataset, name, version):
    reg = DatasetRegistry()
    if name in ("mmlu_sample", "reasoning"):
        assert reg.load(name, version)["prompts"]
    else:
        with pytest.raises(FileNotFoundError):
            reg.load(name, version)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(evals_module.router, prefix="/evals")
    return TestClient(app)


@pytest.mark.parametrize("field,value", [
    ("dataset_name", "../../etc/x"), ("dataset_name", "a/b"), ("dataset_version", "../v1"),
    ("dataset_version", "v1/../../x"), ("run_name", "r" * 101),
    ("models", ["m"] * (MAX_MODELS_PER_RUN + 1)), ("models", [""]), ("models", ["m" * 101]),
])
def test_api_rejects_unsafe_or_oversized_fields(client, field, value):
    resp = client.post("/evals/run", json={field: value})
    assert resp.status_code == 422


def test_api_accepts_normal_requests(client):
    # the background task would call real model APIs; only the request handling is under test
    with patch.object(evals_module, "_run_eval_task", AsyncMock()) as task:
        for body in ({}, {"dataset_name": "reasoning", "dataset_version": "v1", "models": ["a", "b"]}):
            assert client.post("/evals/run", json=body).status_code == 200
    assert task.await_count == 2
    evals_module._run_status.clear()


def test_request_model_defaults_are_unchanged():
    req = RunEvalRequest()
    assert req.dataset_name == "mmlu_sample" and req.dataset_version == "v1"
    assert req.models == ["gpt-4o-mini", "claude-3-haiku-20240307"]
    with pytest.raises(ValidationError):
        RunEvalRequest(dataset_name="../x")
