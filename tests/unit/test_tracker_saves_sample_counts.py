"""The saved metrics file records n_samples, so a later run can tell how comparable it is."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.evaluation.orchestrator import _baseline_counts, _baseline_means
from src.monitoring.tracker import EvalTracker


@patch("src.monitoring.tracker.mlflow")
def test_metrics_file_records_n_samples_and_still_reads_as_a_baseline(mock_mlflow, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = MagicMock()
    run.info.run_id = "r"
    mock_mlflow.start_run.return_value.__enter__.return_value = run
    result = SimpleNamespace(mean=0.8, std=0.1, ci_lower=0.7, ci_upper=0.9, n_samples=37)
    EvalTracker().log_run(
        run_name="x", models=["m"], dataset_name="d", dataset_version="v1",
        metrics_by_model={"m": {"rouge_l": result}}, run_id="run_1",
    )
    data = json.loads((tmp_path / "results" / "run_1_metrics.json").read_text())
    assert data["metrics"]["m"]["rouge_l"]["n_samples"] == 37
    assert _baseline_counts(data) == {"m": {"rouge_l": 37}}
    assert _baseline_means(data) == {"m": {"rouge_l": 0.8}}
