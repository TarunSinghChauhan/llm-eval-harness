"""A check that could not run, or a metric that disappeared, must not look like 'no regressions'."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from src.api.routers import evals as evals_module
from src.api.routers.evals import RunEvalRequest
from src.evaluation.orchestrator import EvalOrchestrator
from src.monitoring.regression import RegressionDetector


# ── detector: metrics the baseline had and this run did not produce ──────────────────

def test_a_model_with_no_metrics_is_flagged_for_every_baseline_metric():
    alerts = RegressionDetector(threshold=0.02).detect(
        {"m": {}}, {"m": {"rouge_l": 0.7, "exact_match": 0.4}}, "r2", "r1"
    )
    assert sorted(a.metric for a in alerts) == ["exact_match", "rouge_l"]
    assert all(a.kind == "missing" and a.severity == "critical" for a in alerts)
    assert all(a.current_value is None and a.delta is None for a in alerts)


def test_a_dropped_metric_is_flagged_while_present_ones_are_still_compared():
    alerts = RegressionDetector(threshold=0.02).detect(
        {"m": {"rouge_l": 0.5}}, {"m": {"rouge_l": 0.75, "bert_score": 0.9}}, "r2", "r1"
    )
    by_metric = {a.metric: a for a in alerts}
    assert by_metric["rouge_l"].kind == "regression"
    assert by_metric["bert_score"].kind == "missing"


def test_a_metric_that_is_still_present_is_not_reported_missing():
    alerts = RegressionDetector(threshold=0.02).detect(
        {"m": {"rouge_l": 0.75}}, {"m": {"rouge_l": 0.75}}, "r2", "r1"
    )
    assert alerts == []


def test_models_not_in_this_run_are_not_reported_missing():
    alerts = RegressionDetector(threshold=0.02).detect(
        {"a": {"rouge_l": 0.75}}, {"a": {"rouge_l": 0.75}, "b": {"rouge_l": 0.7}}, "r2", "r1"
    )
    assert alerts == []


def test_a_baseline_metric_with_no_value_is_not_reported_missing():
    alerts = RegressionDetector(threshold=0.02).detect({"m": {}}, {"m": {"rouge_l": None}}, "r2", "r1")
    assert alerts == []


def test_ordinary_regressions_still_have_the_regression_kind():
    (alert,) = RegressionDetector(threshold=0.02).detect(
        {"m": {"rouge_l": 0.5}}, {"m": {"rouge_l": 0.75}}, "r2", "r1"
    )
    assert alert.kind == "regression" and alert.delta == pytest.approx(-0.25)


@pytest.mark.asyncio
async def test_slack_message_says_missing_instead_of_formatting_none(monkeypatch):
    from src.monitoring import regression
    monkeypatch.setattr(regression.settings, "slack_webhook_url", "https://hooks.slack.test/x")
    detector = RegressionDetector(threshold=0.02)
    alerts = detector.detect({"m": {}}, {"m": {"rouge_l": 0.7}}, "r2", "r1")

    client = AsyncMock()
    client.__aenter__.return_value.post = AsyncMock(return_value=MagicMock(raise_for_status=MagicMock()))
    with patch("src.monitoring.regression.httpx.AsyncClient", return_value=client):
        await detector.send_slack_alert(alerts)
    text = client.__aenter__.return_value.post.call_args.kwargs["json"]["text"]
    assert "missing" in text and "0.7000" in text and "None" not in text


# ── orchestrator: regression_check status ────────────────────────────────────────────

PROMPTS = [{"id": "p0", "prompt": "q", "reference": "ref"}]


async def run_with(baseline_run_id, tmp_path, monkeypatch, baseline_file=None, detect_result=None):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir(exist_ok=True)
    if baseline_file is not None:
        (tmp_path / "results" / f"{baseline_run_id}_metrics.json").write_text(baseline_file)
    with patch("src.evaluation.orchestrator.EvalTracker") as tracker, \
         patch("src.evaluation.orchestrator.RegressionDetector") as detector, \
         patch("src.evaluation.orchestrator.AdversarialTester"), \
         patch("src.evaluation.orchestrator.LLMJudge"), \
         patch("src.evaluation.orchestrator.ModelRunner") as runner, \
         patch("src.evaluation.orchestrator.DatasetRegistry") as registry:
        registry.return_value.load.return_value = {"prompts": PROMPTS}
        runner.return_value.run_all_models = AsyncMock(
            return_value={"m": [SimpleNamespace(prompt_id="p0", response_text="ref")]}
        )
        tracker.return_value.log_run = MagicMock(return_value="mlflow")
        detector.return_value.detect = MagicMock(return_value=detect_result or [])
        detector.return_value.send_slack_alert = AsyncMock()
        orch = EvalOrchestrator()
        orch.scorer.bert_score_batch = lambda preds, refs: [None] * len(preds)
        out = await orch.run("run1", "n", ["m"], include_judge=False, include_adversarial=False,
                             baseline_run_id=baseline_run_id)
        return out, detector.return_value


@pytest.mark.asyncio
async def test_no_baseline_requested(tmp_path, monkeypatch):
    out, _ = await run_with(None, tmp_path, monkeypatch)
    assert out["regression_check"] == "not_requested"


@pytest.mark.asyncio
async def test_a_baseline_that_does_not_exist_is_reported_not_silently_skipped(tmp_path, monkeypatch):
    out, detector = await run_with("nope", tmp_path, monkeypatch)
    assert out["regression_check"] == "baseline_not_found"
    assert out["regressions"] == []
    detector.detect.assert_not_called()


@pytest.mark.asyncio
async def test_a_corrupt_baseline_does_not_abort_the_run(tmp_path, monkeypatch):
    out, detector = await run_with("bad", tmp_path, monkeypatch, baseline_file="{not json")
    assert out["regression_check"] == "baseline_unreadable"
    detector.detect.assert_not_called()
    assert (tmp_path / "results" / "run1_full_results.json").exists()


@pytest.mark.asyncio
async def test_a_found_baseline_is_compared(tmp_path, monkeypatch):
    baseline = '{"metrics": {"m": {"rouge_l": {"mean": 0.9}}}}'
    out, detector = await run_with("base", tmp_path, monkeypatch, baseline_file=baseline)
    assert out["regression_check"] == "done"
    detector.detect.assert_called_once()


@pytest.mark.asyncio
async def test_missing_metric_alerts_carry_their_kind_into_the_output(tmp_path, monkeypatch):
    alert = SimpleNamespace(model="m", metric="rouge_l", delta=None, severity="critical", kind="missing")
    baseline = '{"metrics": {"m": {"rouge_l": {"mean": 0.9}}}}'
    out, _ = await run_with("base", tmp_path, monkeypatch, baseline_file=baseline, detect_result=[alert])
    assert out["regressions"] == [
        {"model": "m", "metric": "rouge_l", "delta": None, "severity": "critical", "kind": "missing"}
    ]


# ── router ───────────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.api.main import app
    evals_module._run_status.clear()
    evals_module._run_results.clear()
    yield TestClient(app)
    evals_module._run_status.clear()
    evals_module._run_results.clear()


def test_a_failed_run_is_a_500_not_a_202_that_never_resolves(client):
    evals_module._run_status["r1"] = "failed: boom"
    resp = client.get("/evals/results/r1")
    assert resp.status_code == 500
    assert "failed: boom" in resp.json()["detail"]


@pytest.mark.parametrize("status", ["pending", "running"])
def test_unfinished_runs_are_still_202(client, status):
    evals_module._run_status["r1"] = status
    assert client.get("/evals/results/r1").status_code == 202


@pytest.mark.parametrize("value", ["../../etc/passwd", "a/b", "a b", "x" * 65, "", "run.1", "abc\n"])
def test_baseline_run_id_must_be_a_plain_id(value):
    with pytest.raises(ValidationError):
        RunEvalRequest(baseline_run_id=value)


@pytest.mark.parametrize("value", [None, "abc12345", "run_1", "a-b-c", "A" * 64])
def test_plain_baseline_run_ids_are_accepted(value):
    assert RunEvalRequest(baseline_run_id=value).baseline_run_id == value
