import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation.runner import ModelRunner
from src.evaluation.dataset_registry import DatasetRegistry
from src.evaluation.scorers.metrics import METRIC_NAMES, MetricScorer, ScoredPair
from src.evaluation.judge.llm_judge import LLMJudge
from src.evaluation.adversarial.red_team import AdversarialTester
from src.monitoring.regression import RegressionDetector
from src.monitoring.tracker import EvalTracker
from src.core.logging import get_logger

logger = get_logger(__name__)


def _baseline_means(data) -> dict[str, dict[str, float]] | None:
    """
    {model: {metric: mean}} from a parsed baseline file, or None when the file is valid JSON
    but not a usable metrics file (a list, no "metrics" object, or no usable mean anywhere).

    The file is only checked for being parseable. Any other shape used to raise
    AttributeError/KeyError/TypeError at the end of the run, after every model had been
    called and scored, and the whole run failed. Individual entries that are malformed or
    not a finite number (a NaN mean is written by json.dump and would compare as neither
    better nor worse) are skipped instead of being compared.
    """
    if not isinstance(data, dict) or not isinstance(data.get("metrics"), dict):
        return None
    means: dict[str, dict[str, float]] = {}
    for model, metrics in data["metrics"].items():
        if not isinstance(metrics, dict):
            continue
        for name, stats in metrics.items():
            mean = stats.get("mean") if isinstance(stats, dict) else None
            if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean):
                continue
            means.setdefault(model, {})[name] = float(mean)
    return means or None


def _baseline_counts(data) -> dict[str, dict[str, int]]:
    """{model: {metric: n_samples}} where the baseline file recorded it (older files did not)."""
    counts: dict[str, dict[str, int]] = {}
    metrics = data.get("metrics") if isinstance(data, dict) else None
    for model, per_metric in (metrics.items() if isinstance(metrics, dict) else []):
        for name, stats in (per_metric.items() if isinstance(per_metric, dict) else []):
            n = stats.get("n_samples") if isinstance(stats, dict) else None
            if isinstance(n, int) and not isinstance(n, bool):
                counts.setdefault(model, {})[name] = n
    return counts


class EvalOrchestrator:
    """
    Orchestrates a full evaluation run:
    1. Load dataset
    2. Run models in parallel
    3. Score with ROUGE-L, BERTScore, exact match
    4. Judge with LLM ensemble
    5. Red-team adversarial testing
    6. Detect regressions vs baseline
    7. Log everything to MLflow
    8. Save results to disk
    """

    def __init__(self):
        self.runner = ModelRunner()
        self.registry = DatasetRegistry()
        self.scorer = MetricScorer()
        self.judge = LLMJudge()
        self.adversarial = AdversarialTester()
        self.detector = RegressionDetector()
        self.tracker = EvalTracker()

    async def run(
        self,
        run_id: str,
        run_name: str,
        models: list[str],
        dataset_name: str = "mmlu_sample",
        dataset_version: str = "v1",
        include_judge: bool = True,
        include_adversarial: bool = True,
        baseline_run_id: str | None = None,
    ) -> dict:
        logger.info("eval_run_started", run_id=run_id, models=models, dataset=dataset_name)
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)

        # ── 1. Load dataset ───────────────────────────────────────────────────
        dataset = self.registry.load(dataset_name, dataset_version)
        prompts = dataset["prompts"]
        logger.info("dataset_loaded", n_prompts=len(prompts))

        # ── 2. Run all models ─────────────────────────────────────────────────
        model_responses = await self.runner.run_all_models(models, prompts)

        # ── 3. Score each model ───────────────────────────────────────────────
        metrics_by_model = {}
        scored_by_model = {}
        unavailable_by_model = {}
        failed_by_model = {}
        scored_counts = {}

        for model, responses in model_responses.items():
            resp_map = {r.prompt_id: r for r in responses}
            predictions, references, ids = [], [], []

            # Prompts whose model call failed are missing from resp_map. Without recording them,
            # a model that answered 1 of 50 prompts was reported with the score of that one answer
            # (or, if all calls failed, with 0.0 scores that read as a total regression).
            failed_ids = [p["id"] for p in prompts if p["id"] not in resp_map]
            scored_counts[model] = len(prompts) - len(failed_ids)
            if failed_ids:
                failed_by_model[model] = failed_ids
                logger.warning(
                    "model_prompts_failed", model=model, failed=len(failed_ids), total=len(prompts),
                )

            for p in prompts:
                if p["id"] in resp_map:
                    predictions.append(resp_map[p["id"]].response_text)
                    references.append(p["reference"])
                    ids.append(p["id"])

            if not ids:
                # Nothing to score: report no metrics rather than 0.0, which would look like
                # the model got every answer wrong (and trip regression alerts).
                scored_by_model[model] = []
                metrics_by_model[model] = {}
                logger.error("model_has_no_responses", model=model, total=len(prompts))
                continue

            scored_pairs = self.scorer.score_all(predictions, references, ids)
            scored_by_model[model] = scored_pairs
            metrics_by_model[model] = self.scorer.aggregate(scored_pairs)
            missing = [m for m in METRIC_NAMES if m not in metrics_by_model[model]]
            if missing:
                unavailable_by_model[model] = missing
                logger.warning("metrics_unavailable", model=model, metrics=missing)

            logger.info(
                "model_scored",
                model=model,
                rouge_l=metrics_by_model[model]["rouge_l"].mean,
                bert_score=getattr(metrics_by_model[model].get("bert_score"), "mean", None),
                exact_match=metrics_by_model[model]["exact_match"].mean,
            )

        # ── 4. LLM-as-judge ───────────────────────────────────────────────────
        judge_results_by_model = {}
        kappa_by_model = {}
        kappa_n_by_model = {}
        judge_coverage_by_model = {}
        if include_judge:
            for model, responses in model_responses.items():
                resp_map = {r.prompt_id: r for r in responses}
                items = [
                    {
                        "prompt_id": p["id"],
                        "model_judged": model,
                        "question": p["prompt"],
                        "reference": p["reference"],
                        "response": resp_map[p["id"]].response_text,
                    }
                    for p in prompts if p["id"] in resp_map
                ]
                judge_results = await self.judge.judge_batch(items)
                judge_results_by_model[model] = judge_results

                # How much of the run the judges really covered. Without this a model whose judge
                # calls mostly failed showed a kappa over a handful of items (or no kappa at all,
                # which looked the same as "judge not requested").
                n_both = sum(
                    1 for r in judge_results if r.gpt_score is not None and r.claude_score is not None
                )
                n_one = sum(
                    1 for r in judge_results if (r.gpt_score is None) != (r.claude_score is None)
                )
                judge_coverage_by_model[model] = {
                    "n_items": len(items),
                    "both_judges": n_both,
                    "one_judge": n_one,
                    # includes items whose judging raised and so produced no result at all
                    "no_judge": len(items) - n_both - n_one,
                }
                if n_both < len(items):
                    logger.warning("judge_incomplete", model=model, **judge_coverage_by_model[model])

                # Kappa compares the two judges on the SAME items, so keep only items
                # that both judges scored. Filtering each judge's list on its own would
                # misalign the pairs (and return 0.0 when the lengths differ) whenever a
                # judge call failed on some items.
                paired = [
                    (r.gpt_score, r.claude_score)
                    for r in judge_results
                    if r.gpt_score is not None and r.claude_score is not None
                ]
                if paired:
                    gpt_scores = [g for g, _ in paired]
                    claude_scores = [c for _, c in paired]
                    kappa = self.judge.cohens_kappa(gpt_scores, claude_scores)
                    kappa_by_model[model] = kappa
                    kappa_n_by_model[model] = len(paired)
                    logger.info(
                        "judge_agreement", model=model, cohens_kappa=kappa,
                        n_pairs=len(paired), n_items=len(items),
                    )

        # ── 5. Adversarial red-teaming ────────────────────────────────────────
        adversarial_by_model = {}
        if include_adversarial:
            for model in models:
                adv_results = await self.adversarial.test_model(model)
                adversarial_by_model[model] = self.adversarial.summarize(adv_results)

        # ── 6. Regression detection ───────────────────────────────────────────
        regression_alerts = []
        regression_check = "not_requested"
        if baseline_run_id:
            baseline_path = results_dir / f"{baseline_run_id}_metrics.json"
            baseline_data = None
            if not baseline_path.exists():
                regression_check = "baseline_not_found"
            else:
                try:
                    with open(baseline_path) as f:
                        baseline_data = json.load(f)
                except (OSError, ValueError):
                    regression_check = "baseline_unreadable"
            if baseline_data is None:
                # Used to be silent: "regressions": [] then read as "checked, none found".
                logger.warning(
                    "regression_check_skipped", reason=regression_check,
                    baseline_run_id=baseline_run_id, path=str(baseline_path),
                )
            else:
                regression_check = "done"
                current_means = {
                    model: {k: v.mean for k, v in metrics.items()}
                    for model, metrics in metrics_by_model.items()
                }
                baseline_means = _baseline_means(baseline_data)
                if baseline_means is None:
                    regression_check = "baseline_unreadable"
                    logger.warning(
                        "regression_check_skipped", reason=regression_check,
                        baseline_run_id=baseline_run_id, path=str(baseline_path),
                    )
                else:
                    regression_alerts = self.detector.detect(
                        current_means, baseline_means, run_id, baseline_run_id,
                        current_counts={
                            model: {k: v.n_samples for k, v in metrics.items()}
                            for model, metrics in metrics_by_model.items()
                        },
                        baseline_counts=_baseline_counts(baseline_data),
                    )
                    if regression_alerts:
                        await self.detector.send_slack_alert(regression_alerts)

        # ── 7. Log to MLflow ──────────────────────────────────────────────────
        adv_summary = select_primary_adversarial_summary(adversarial_by_model, models)
        mlflow_run_id = self.tracker.log_run(
            run_name=run_name,
            models=models,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            metrics_by_model=metrics_by_model,
            adversarial_summary=adv_summary,
            run_id=run_id,
        )

        # ── 8. Build and save full results ────────────────────────────────────
        output = {
            "run_id": run_id,
            "run_name": run_name,
            "mlflow_run_id": mlflow_run_id,
            "dataset": dataset_name,
            "dataset_version": dataset_version,
            "n_prompts": len(prompts),
            "models": models,
            "complete": not failed_by_model,  # False if any model call failed
            "n_scored": scored_counts,  # prompts each model answered, out of n_prompts
            "failed_prompts": failed_by_model,  # {model: [prompt ids whose call failed]}
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "metrics": {
                model: {
                    k: {
                        "mean": v.mean,
                        "std": v.std,
                        "ci_lower": v.ci_lower,
                        "ci_upper": v.ci_upper,
                        "n_samples": v.n_samples,
                    }
                    for k, v in metrics.items()
                }
                for model, metrics in metrics_by_model.items()
            },
            "judge_kappa": kappa_by_model,
            "judge_kappa_n": kappa_n_by_model,  # items both judges scored, per model
            # per model: n_items, both_judges, one_judge, no_judge (empty when the judge was not run)
            "judge_coverage": judge_coverage_by_model,
            "unavailable_metrics": unavailable_by_model,  # e.g. {"model": ["bert_score"]}
            "adversarial": adversarial_by_model,
            "regression_check": regression_check,  # not_requested | done | baseline_not_found | baseline_unreadable
            "regressions": [
                {
                    "model": a.model,
                    "metric": a.metric,
                    "delta": a.delta,
                    "severity": a.severity,
                    "kind": getattr(a, "kind", "regression"),
                    # only when known: how many prompts each side's mean is over
                    **{k: getattr(a, k) for k in ("current_n", "baseline_n") if getattr(a, k, None) is not None},
                }
                for a in regression_alerts
            ],
        }

        output_path = results_dir / f"{run_id}_full_results.json"
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

        logger.info("eval_run_complete", run_id=run_id, output_path=str(output_path))
        return output

    async def close(self):
        await self.runner.close()


def select_primary_adversarial_summary(adversarial_by_model: dict, models: list[str]) -> dict | None:
    """Selects the adversarial summary for the first model in the list, for MLflow logging.
    Note: this only reports adversarial results for models[0] — other models' adversarial
    results are computed but not included in this particular summary."""
    if not adversarial_by_model:
        return None
    return adversarial_by_model.get(models[0])
