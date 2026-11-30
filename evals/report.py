"""Eval reports: a JSON file with every case run, and a console table of the summary."""

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.dataset import Case, Tag
from evals.judge import Metric
from evals.runner import (
    NOT_YET_RUNNABLE_TAGS,
    EvalResult,
    MetricSummary,
    RetrievalMetric,
    Summary,
)

# Judge scores mean little until they are checked against human labels.
CALIBRATION_STATUS = "not yet calibrated"
NOT_YET_RUNNABLE = "not yet runnable"

_COLUMNS: dict[str, str] = {
    RetrievalMetric.RECALL: "recall@k",
    RetrievalMetric.PRECISION: "prec@k",
    RetrievalMetric.MRR: "mrr",
    Metric.FAITHFULNESS: "faithful",
    Metric.ANSWER_RELEVANCY: "relevant",
    Metric.CORRECTNESS: "correct",
    Metric.CONTEXT_RECALL: "ctx_recall",
}


def build_report(
    result: EvalResult,
    summary: Summary,
    cases: Iterable[Case],
    *,
    judge_model: str,
    created_at: datetime,
) -> dict[str, Any]:
    by_id = {case.id: case for case in cases}
    skipped = [by_id[case_id] for case_id in result.not_yet_runnable]
    return {
        "created_at": created_at.isoformat(),
        "system": result.system,
        "runs": result.runs,
        "k": result.k,
        "judge": {
            "model": judge_model,
            "prompt_versions": {str(m): v for m, v in result.prompt_versions.items()},
            "calibration": CALIBRATION_STATUS,
            "cost_usd": result.judge_cost_usd,
            "usage": asdict(result.judge_usage),
        },
        "summary": {
            "overall": _metrics(summary.overall),
            "by_tag": {str(tag): _metrics(m) for tag, m in summary.by_tag.items()},
            "by_language": {str(lang): _metrics(m) for lang, m in summary.by_language.items()},
        },
        "not_yet_runnable": {
            "reason": "needs permission-aware retrieval (Phase C)",
            "case_ids": list(result.not_yet_runnable),
            "by_tag": _not_runnable_by_tag(skipped),
        },
        "case_runs": [
            {
                "case_id": cr.case_id,
                "run": cr.run,
                "retrieved_doc_ids": list(cr.retrieved_doc_ids),
                "answer": cr.answer,
                "scores": {str(metric): score for metric, score in cr.scores.items()},
                "judge": {
                    str(jr.metric): {"labels": list(jr.labels), "verdict": jr.verdict.model_dump()}
                    for jr in cr.judge_results
                },
                "judge_failures": [
                    {"metric": str(f.metric), "error": f.error, "cost_usd": f.cost_usd}
                    for f in cr.judge_failures
                ],
            }
            for cr in result.case_runs
        ],
    }


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def format_table(report: Mapping[str, Any]) -> str:
    """The summary as a fixed-width table: mean ± spread per metric, one row per group."""
    summary = report["summary"]
    rows: list[tuple[str, Mapping[str, Any]]] = [("overall", summary["overall"])]
    rows += [(f"tag: {tag}", m) for tag, m in summary["by_tag"].items()]
    rows += [(f"lang: {lang}", m) for lang, m in summary["by_language"].items()]

    label_width = max(len(label) for label, _ in rows)
    cell_width = 11
    header = " " * label_width + "".join(f"{name:>{cell_width}}" for name in _COLUMNS.values())
    lines = [
        f"System: {report['system']}  runs: {report['runs']}  k: {report['k']}",
        "",
        header,
    ]
    for label, metrics in rows:
        cells = "".join(f"{_cell(metrics.get(key)):>{cell_width}}" for key in _COLUMNS)
        lines.append(f"{label:<{label_width}}{cells}")

    lines.append("")
    for tag, count in report["not_yet_runnable"]["by_tag"].items():
        lines.append(f"tag: {tag}: {NOT_YET_RUNNABLE} ({count} cases)")
    judge = report["judge"]
    usage = judge["usage"]
    tokens = (
        usage["input_tokens"]
        + usage["cache_write_tokens"]
        + usage["cache_read_tokens"]
        + usage["output_tokens"]
    )
    lines.append(
        f"Judge: {judge['model']}, ${judge['cost_usd']:.4f}, {tokens:,} tokens. "
        f"Judge metrics are {judge['calibration']}."
    )
    lines.append("Cells are mean±spread across runs; '-' means no case was scored.")
    return "\n".join(lines)


def _metrics(metrics: Mapping[str, MetricSummary]) -> dict[str, dict[str, float | int]]:
    return {name: asdict(m) for name, m in metrics.items()}


def _not_runnable_by_tag(cases: Iterable[Case]) -> dict[str, int]:
    counts = Counter(tag for case in cases for tag in case.tags & NOT_YET_RUNNABLE_TAGS)
    return {str(tag): counts[tag] for tag in Tag if counts[tag]}


def _cell(metric: Mapping[str, Any] | None) -> str:
    if metric is None:
        return "-"
    return f"{metric['mean']:.2f}±{metric['spread']:.2f}"
