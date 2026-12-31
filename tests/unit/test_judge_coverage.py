"""The judge reports what it measured, and the results say how much of the run it covered."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.evaluation.judge.llm_judge import JudgeScore, LLMJudge
from src.evaluation.orchestrator import EvalOrchestrator

PROMPTS = [{"id": f"p{i}", "prompt": "q", "reference": "ref"} for i in range(4)]


def score(value):
    return JudgeScore("p", "m", "judge", value, "r", "{}")


async def judge_once(gpt, claude):
    judge = LLMJudge.__new__(LLMJudge)
    with patch.object(judge, "_judge_openai", AsyncMock(return_value=gpt)), \
         patch.object(judge, "_judge_anthropic", AsyncMock(return_value=claude)):
        return await judge.judge_single("p", "m", "q", "ref", "resp")


async def test_both_judges_failing_is_no_score_not_zero():
    result = await judge_once(None, None)
    assert result.ensemble_score is None
    assert result.agreement is None


async def test_one_judge_gives_a_score_but_no_agreement_figure():
    result = await judge_once(score(9.0), None)
    assert result.ensemble_score == 9.0
    assert result.agreement is None


async def test_a_genuine_zero_from_a_judge_is_still_a_zero():
    result = await judge_once(score(0.0), score(0.0))
    assert result.ensemble_score == 0.0
    assert result.agreement == 1.0


async def test_two_judges_still_average_and_agree_as_before():
    result = await judge_once(score(8.0), score(6.0))
    assert result.ensemble_score == 7.0
    assert result.agreement == 0.8


async def run_orchestrator(judge_results, tmp_path, monkeypatch, include_judge=True):
    monkeypatch.chdir(tmp_path)
    responses = {"m": [SimpleNamespace(prompt_id=p["id"], response_text="ref") for p in PROMPTS]}
    with patch("src.evaluation.orchestrator.EvalTracker") as tracker, \
         patch("src.evaluation.orchestrator.RegressionDetector"), \
         patch("src.evaluation.orchestrator.AdversarialTester"), \
         patch("src.evaluation.orchestrator.LLMJudge") as judge, \
         patch("src.evaluation.orchestrator.ModelRunner") as runner, \
         patch("src.evaluation.orchestrator.DatasetRegistry") as registry:
        registry.return_value.load.return_value = {"prompts": PROMPTS}
        runner.return_value.run_all_models = AsyncMock(return_value=responses)
        tracker.return_value.log_run = MagicMock(return_value="mlflow")
        judge.return_value.judge_batch = AsyncMock(return_value=judge_results)
        judge.return_value.cohens_kappa = MagicMock(return_value=0.5)
        orch = EvalOrchestrator()
        orch.scorer.bert_score_batch = lambda preds, refs: [None] * len(preds)
        return await orch.run(
            "run1", "name", ["m"], include_judge=include_judge, include_adversarial=False,
        )


def result(gpt, claude):
    return SimpleNamespace(gpt_score=gpt, claude_score=claude)


async def test_coverage_counts_both_one_and_none(tmp_path, monkeypatch):
    # 4 items: one scored by both, one by a single judge, one by neither, and one that raised
    # inside judge_batch (so it is simply absent from the list)
    results = [result(8.0, 6.0), result(7.0, None), result(None, None)]
    out = await run_orchestrator(results, tmp_path, monkeypatch)
    assert out["judge_coverage"] == {
        "m": {"n_items": 4, "both_judges": 1, "one_judge": 1, "no_judge": 2}
    }


async def test_a_run_where_every_judge_call_failed_is_visible(tmp_path, monkeypatch):
    out = await run_orchestrator([result(None, None)] * 4, tmp_path, monkeypatch)
    assert out["judge_kappa"] == {}
    assert out["judge_coverage"]["m"] == {"n_items": 4, "both_judges": 0, "one_judge": 0, "no_judge": 4}


async def test_full_coverage_is_reported_too(tmp_path, monkeypatch):
    out = await run_orchestrator([result(8.0, 6.0)] * 4, tmp_path, monkeypatch)
    assert out["judge_coverage"]["m"] == {"n_items": 4, "both_judges": 4, "one_judge": 0, "no_judge": 0}
    assert out["judge_kappa_n"] == {"m": 4}


async def test_no_coverage_entry_when_the_judge_was_not_requested(tmp_path, monkeypatch):
    out = await run_orchestrator([], tmp_path, monkeypatch, include_judge=False)
    assert out["judge_coverage"] == {}
