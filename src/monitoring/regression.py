import json
from dataclasses import dataclass
from datetime import datetime, timezone


def select_alert_emoji(has_critical: bool) -> str:
    return "\U0001F6A8" if has_critical else "\u26A0\uFE0F"


def select_severity_icon(severity: str) -> str:
    return "\U0001F534" if severity == "critical" else "\U0001F7E1"

import httpx

from src.core.config import get_settings
from src.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class RegressionAlert:
    model: str
    metric: str
    baseline_value: float
    current_value: float | None  # None when the metric was not produced in this run
    delta: float | None
    threshold: float
    severity: str  # warning | critical
    run_id: str
    baseline_run_id: str
    detected_at: str
    kind: str = "regression"  # regression | missing
    # How many samples each side's mean is over. A run where some model calls failed averages
    # fewer prompts than the baseline did; without these the alert reads as like for like.
    current_n: int | None = None
    baseline_n: int | None = None


def _n(counts, model: str, metric: str) -> int | None:
    value = ((counts or {}).get(model) or {}).get(metric)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def coverage_note(alert: "RegressionAlert") -> str:
    """' (n=40 vs baseline n=50)' when the two means are over different numbers of samples."""
    if alert.current_n is None or alert.baseline_n is None or alert.current_n == alert.baseline_n:
        return ""
    return f" (n={alert.current_n} vs baseline n={alert.baseline_n})"


class RegressionDetector:
    """
    Detects metric regressions between eval runs.
    Fires alerts when a metric drops beyond the configured threshold.
    """

    def __init__(self, threshold: float | None = None):
        # `or` would turn an explicit 0.0 (flag any drop at all) into the default.
        self.threshold = settings.regression_threshold if threshold is None else threshold

    def detect(
        self,
        current_metrics: dict[str, dict[str, float]],
        baseline_metrics: dict[str, dict[str, float]],
        run_id: str,
        baseline_run_id: str,
        current_counts: dict[str, dict[str, int]] | None = None,
        baseline_counts: dict[str, dict[str, int]] | None = None,
    ) -> list[RegressionAlert]:
        """
        current_metrics:  {model: {metric: mean_value}}
        baseline_metrics: {model: {metric: mean_value}}
        current_counts / baseline_counts: optional {model: {metric: n_samples}}, recorded on
        the alerts so a comparison of means over different numbers of prompts is visible.
        """
        alerts = []

        for model in current_metrics:
            if model not in baseline_metrics:
                continue

            for metric, current_val in current_metrics[model].items():
                baseline_val = baseline_metrics[model].get(metric)
                if baseline_val is None:
                    continue

                delta = current_val - baseline_val

                # Regression = metric got worse (lower is worse for accuracy metrics)
                if delta < -self.threshold:
                    severity = "critical" if abs(delta) > self.threshold * 2 else "warning"
                    alert = RegressionAlert(
                        model=model,
                        metric=metric,
                        baseline_value=round(baseline_val, 4),
                        current_value=round(current_val, 4),
                        delta=round(delta, 4),
                        threshold=self.threshold,
                        severity=severity,
                        run_id=run_id,
                        baseline_run_id=baseline_run_id,
                        detected_at=datetime.now(timezone.utc).isoformat(),
                        current_n=_n(current_counts, model, metric),
                        baseline_n=_n(baseline_counts, model, metric),
                    )
                    alerts.append(alert)
                    logger.warning(
                        "regression_detected",
                        model=model,
                        metric=metric,
                        delta=delta,
                        severity=severity,
                    )

            # A metric the baseline had and this run did not produce (a model whose calls all failed,
            # or a scorer that was unavailable) is not "no regression". Since failures stopped being
            # scored as 0.0, these cases raised no alert at all.
            for metric, baseline_val in baseline_metrics[model].items():
                if baseline_val is None or metric in current_metrics[model]:
                    continue
                alerts.append(RegressionAlert(
                    model=model,
                    metric=metric,
                    baseline_value=round(baseline_val, 4),
                    current_value=None,
                    delta=None,
                    threshold=self.threshold,
                    severity="critical",
                    run_id=run_id,
                    baseline_run_id=baseline_run_id,
                    detected_at=datetime.now(timezone.utc).isoformat(),
                    kind="missing",
                    baseline_n=_n(baseline_counts, model, metric),
                ))
                logger.warning("metric_missing_from_run", model=model, metric=metric)

        return alerts

    async def send_slack_alert(self, alerts: list[RegressionAlert]) -> None:
        if not alerts or not settings.slack_webhook_url:
            return

        critical = [a for a in alerts if a.severity == "critical"]
        warnings = [a for a in alerts if a.severity == "warning"]

        emoji = select_alert_emoji(bool(critical))
        lines = [f"{emoji} *LLM Eval Regression Detected*\n"]

        for alert in alerts:
            icon = select_severity_icon(alert.severity)
            if alert.kind == "missing":
                lines.append(
                    f"{icon} `{alert.model}` | `{alert.metric}` | "
                    f"{alert.baseline_value:.4f} → *missing* (not produced in this run)"
                )
                continue
            lines.append(
                f"{icon} `{alert.model}` | `{alert.metric}` | "
                f"{alert.baseline_value:.4f} → {alert.current_value:.4f} "
                f"(Δ {alert.delta:+.4f}){coverage_note(alert)}"
            )

        lines.append(f"\n_Run ID: {alerts[0].run_id}_")
        lines.append(f"_Baseline: {alerts[0].baseline_run_id}_")

        payload = {"text": "\n".join(lines)}
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(settings.slack_webhook_url, json=payload, timeout=5)
                resp.raise_for_status()
            logger.info("slack_alert_sent", n_alerts=len(alerts))
        except Exception as e:
            logger.error("slack_alert_failed", error=str(e))
