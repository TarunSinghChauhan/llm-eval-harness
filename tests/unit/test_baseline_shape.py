"""A baseline file that parses but has the wrong shape must not abort a finished run."""
import json

import pytest

from src.evaluation.orchestrator import _baseline_means
from tests.unit.test_regression_reporting import run_with


GOOD = {"metrics": {"m": {"rouge_l": {"mean": 0.9}, "exact_match": {"mean": 0.5}}}}


def test_a_well_formed_baseline_is_read():
    assert _baseline_means(GOOD) == {"m": {"rouge_l": 0.9, "exact_match": 0.5}}


@pytest.mark.parametrize("data", [[], "x", 3, None, {}, {"metrics": []}, {"metrics": {}},
                                  {"other": 1}, {"metrics": {"m": {}}},
                                  {"metrics": {"m": {"rouge_l": {"mean": None}}}}])
def test_files_with_no_usable_metrics_are_rejected(data):
    assert _baseline_means(data) is None


def test_malformed_entries_are_skipped_but_good_ones_kept():
    data = {"metrics": {
        "m": {"rouge_l": {"mean": 0.8}, "bad1": 0.3, "bad2": {}, "bad3": {"mean": "high"},
              "bad4": {"mean": float("nan")}, "bad5": {"mean": True}},
        "junk": "text",
    }}
    assert _baseline_means(data) == {"m": {"rouge_l": 0.8}}


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    "[]", "{}", '{"metrics": []}', '{"metrics": {"m": {"rouge_l": 0.9}}}',
    '{"metrics": {"m": {"rouge_l": {}}}}',
])
async def test_a_wrong_shaped_baseline_is_reported_and_the_run_completes(tmp_path, monkeypatch, content):
    out, detector = await run_with("base", tmp_path, monkeypatch, baseline_file=content)
    assert out["regression_check"] == "baseline_unreadable"
    assert out["regressions"] == []
    detector.detect.assert_not_called()
    assert (tmp_path / "results" / "run1_full_results.json").exists()


@pytest.mark.asyncio
async def test_a_good_baseline_is_still_compared(tmp_path, monkeypatch):
    out, detector = await run_with("base", tmp_path, monkeypatch, baseline_file=json.dumps(GOOD))
    assert out["regression_check"] == "done"
    detector.detect.assert_called_once()
    assert detector.detect.call_args.args[1] == {"m": {"rouge_l": 0.9, "exact_match": 0.5}}
