"""Regression gate: compares overall metric means with minimums from the settings.

A metric fails when its overall mean is below its minimum, or when it has a minimum but no
case produced a score (a gate that can't measure must not pass). A minimum of 0 turns the
check off.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from core.config import Settings
from evals.judge import Metric
from evals.runner import MetricSummary, RetrievalMetric


@dataclass(frozen=True)
class GateCheck:
    metric: str
    minimum: float
    # None when no case produced a score.
    mean: float | None

    @property
    def passed(self) -> bool:
        return self.mean is not None and self.mean >= self.minimum

    def describe(self) -> str:
        if self.mean is None:
            return f"FAIL {self.metric}: no scores (minimum {self.minimum:.2f})"
        verdict = "pass" if self.passed else "FAIL"
        return f"{verdict} {self.metric}: {self.mean:.3f} (minimum {self.minimum:.2f})"


def thresholds(settings: Settings) -> dict[str, float]:
    return {
        RetrievalMetric.RECALL: settings.eval_min_recall_at_k,
        RetrievalMetric.PRECISION: settings.eval_min_precision_at_k,
        RetrievalMetric.MRR: settings.eval_min_mrr,
        Metric.FAITHFULNESS: settings.eval_min_faithfulness,
        Metric.ANSWER_RELEVANCY: settings.eval_min_answer_relevancy,
        Metric.CORRECTNESS: settings.eval_min_correctness,
        Metric.CONTEXT_RECALL: settings.eval_min_context_recall,
    }


def check_gate(
    overall: Mapping[str, MetricSummary], minimums: Mapping[str, float]
) -> list[GateCheck]:
    checks = []
    for metric, minimum in minimums.items():
        if minimum <= 0:
            continue
        summary = overall.get(metric)
        checks.append(GateCheck(str(metric), minimum, summary.mean if summary else None))
    return checks
