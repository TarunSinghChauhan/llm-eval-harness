"""An alert must show when its two means are over different numbers of prompts."""
import json

import pytest

from src.evaluation.orchestrator import _baseline_counts
from src.monitoring.regression import RegressionAlert, RegressionDetector, coverage_note
from tests.unit.test_regression_reporting import run_with


def detect(**kw):
    return RegressionDetector(threshold=0.02).detect(
        {"m": {"rouge_l": 0.5}}, {"m": {"rouge_l": 0.75}}, "r2", "r1", **kw
    )


def test_alert_records_both_sample_counts():
    (a,) = detect(current_counts={"m": {"rouge_l": 5}}, baseline_counts={"m": {"rouge_l": 50}})
    assert (a.current_n, a.baseline_n) == (5, 50)
    assert coverage_note(a) == " (n=5 vs baseline n=50)"


def test_matching_counts_add_no_note():
    (a,) = detect(current_counts={"m": {"rouge_l": 50}}, baseline_counts={"m": {"rouge_l": 50}})
    assert coverage_note(a) == ""


def test_unknown_counts_add_no_note_and_old_callers_still_work():
    (a,) = detect()
    assert a.current_n is None and a.baseline_n is None and coverage_note(a) == ""
    (b,) = detect(current_counts={"m": {"rouge_l": 5}})  # baseline file from before counts were saved
    assert coverage_note(b) == ""


def test_a_missing_metric_alert_keeps_the_baseline_count():
    (a,) = RegressionDetector(threshold=0.02).detect(
        {"m": {}}, {"m": {"rouge_l": 0.7}}, "r2", "r1", baseline_counts={"m": {"rouge_l": 50}}
    )
    assert a.kind == "missing" and a.baseline_n == 50 and a.current_n is None


def test_bad_count_values_are_ignored():
    (a,) = detect(current_counts={"m": {"rouge_l": True}}, baseline_counts={"m": {"rouge_l": "50"}})
    assert a.current_n is None and a.baseline_n is None


def test_baseline_counts_are_read_defensively():
    data = {"metrics": {"m": {"rouge_l": {"mean": 0.5, "n_samples": 50}, "x": {"mean": 1},
                              "y": {"n_samples": True}, "z": 3}, "j": "text"}}
    assert _baseline_counts(data) == {"m": {"rouge_l": 50}}
    assert _baseline_counts([]) == {} and _baseline_counts({"metrics": []}) == {}


@pytest.mark.asyncio
async def test_slack_line_shows_the_difference():
    sent = {}

    class FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, json, timeout):
            sent["text"] = json["text"]
            class R:
                def raise_for_status(self): pass
            return R()

    import src.monitoring.regression as reg
    alert = RegressionAlert("m", "rouge_l", 0.75, 0.5, -0.25, 0.02, "critical", "r2", "r1", "t",
                            current_n=5, baseline_n=50)
    det = RegressionDetector(threshold=0.02)
    orig_url, orig_client = reg.settings.slack_webhook_url, reg.httpx.AsyncClient
    reg.settings.slack_webhook_url = "http://example.invalid/hook"
    reg.httpx.AsyncClient = FakeClient
    try:
        await det.send_slack_alert([alert])
    finally:
        reg.settings.slack_webhook_url, reg.httpx.AsyncClient = orig_url, orig_client
    assert "(n=5 vs baseline n=50)" in sent["text"]


@pytest.mark.asyncio
async def test_the_orchestrator_passes_counts_and_reports_them(tmp_path, monkeypatch):
    base = {"metrics": {"m": {"rouge_l": {"mean": 0.9, "n_samples": 50}}}}
    out, detector = await run_with("base", tmp_path, monkeypatch, baseline_file=json.dumps(base))
    kwargs = detector.detect.call_args.kwargs
    assert kwargs["baseline_counts"] == {"m": {"rouge_l": 50}}
    assert set(kwargs["current_counts"]["m"]) >= {"rouge_l"}
