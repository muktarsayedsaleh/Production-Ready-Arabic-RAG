"""The JSON report, the console table, and `python -m evals.run` on the real golden set."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import evals.run
from core.config import get_settings
from evals.dataset import Tag
from evals.judge import Metric
from evals.report import CALIBRATION_STATUS, NOT_YET_RUNNABLE, format_table
from evals.runner import RetrievalMetric
from tests.evals.fake_judge_llm import CALL_COST, FakeLLM


@pytest.fixture
def judge_llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeLLM]:
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("EVAL_RUNS", "2")
    monkeypatch.setenv("EVAL_MAX_COST_USD", "100")
    get_settings.cache_clear()
    llm = FakeLLM()
    monkeypatch.setattr(evals.run, "ClaudeClient", lambda *args, **kwargs: llm)
    yield llm
    get_settings.cache_clear()


def run(tmp_path: Path, *args: str) -> tuple[int, dict[str, Any]]:
    output = tmp_path / "report.json"
    code = evals.run.main(["--output", str(output), *args])
    report = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    return code, report


def test_scripted_run_writes_a_full_report(
    judge_llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, report = run(tmp_path)
    assert code == 0
    assert report["system"] == "scripted"
    assert report["runs"] == 2
    assert report["judge"]["model"] == "claude-sonnet-5-5"
    assert report["judge"]["calibration"] == CALIBRATION_STATUS
    assert set(report["judge"]["prompt_versions"]) == {str(m) for m in Metric}
    assert report["judge"]["cost_usd"] == pytest.approx(judge_llm.calls * CALL_COST)

    overall = report["summary"]["overall"]
    # The scripted system retrieves exactly the source documents.
    assert overall[RetrievalMetric.RECALL]["mean"] == 1.0
    assert overall[RetrievalMetric.MRR]["mean"] == 1.0
    with_reference = [cr for cr in report["case_runs"] if Metric.CORRECTNESS in cr["scores"]]
    assert overall[Metric.CORRECTNESS] == {
        "mean": 1.0,
        "spread": 0.0,
        "scored": len(with_reference),
    }

    # Every runnable tag and language has a row; personal and leakage are listed instead.
    assert set(report["summary"]["by_tag"]) == {
        str(tag) for tag in Tag if tag not in {Tag.PERSONAL, Tag.LEAKAGE}
    }
    assert set(report["summary"]["by_language"]) == {"ar", "en", "mixed"}
    assert report["not_yet_runnable"]["by_tag"] == {"personal": 5, "leakage": 4}

    runnable = 51 - len(report["not_yet_runnable"]["case_ids"])
    assert len(report["case_runs"]) == 2 * runnable
    first = report["case_runs"][0]
    assert set(first) >= {"case_id", "run", "retrieved_doc_ids", "answer", "scores", "judge"}

    out = capsys.readouterr().out
    assert "System: scripted  runs: 2" in out
    assert f"tag: personal: {NOT_YET_RUNNABLE} (5 cases)" in out
    assert CALIBRATION_STATUS in out


def test_flags_override_settings(judge_llm: FakeLLM, tmp_path: Path) -> None:
    code, report = run(tmp_path, "--runs", "1")
    assert code == 0
    assert report["runs"] == 1


def test_spending_cap_exits_with_an_error_and_no_report(
    judge_llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, report = run(tmp_path, "--max-cost-usd", "0.05")
    assert code == 2
    assert report == {}
    assert "Eval stopped" in capsys.readouterr().err


def test_rejects_non_positive_limits(judge_llm: FakeLLM, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run(tmp_path, "--runs", "0")


def test_gate_passes_when_every_mean_meets_its_minimum(
    judge_llm: FakeLLM, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake judge finds no claims, so faithfulness has no scores to gate on.
    monkeypatch.setenv("EVAL_MIN_FAITHFULNESS", "0")
    get_settings.cache_clear()
    code, report = run(tmp_path, "--runs", "1", "--gate")
    assert code == 0
    assert report["gate"]["passed"] is True
    assert {check["metric"] for check in report["gate"]["checks"]} == {
        "recall@k",
        "mrr",
        "answer_relevancy",
        "correctness",
        "context_recall",
    }


def test_gate_fails_when_a_minimum_is_above_the_score(
    judge_llm: FakeLLM,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EVAL_MIN_FAITHFULNESS", "0")
    # The scripted system's precision@5 is about 0.24.
    monkeypatch.setenv("EVAL_MIN_PRECISION_AT_K", "0.5")
    get_settings.cache_clear()
    code, report = run(tmp_path, "--runs", "1", "--gate")
    assert code == 1
    assert report["gate"]["passed"] is False
    out = capsys.readouterr()
    assert "FAIL precision@k" in out.out
    assert "Gate failed." in out.err


def test_gate_fails_on_a_gated_metric_without_scores(judge_llm: FakeLLM, tmp_path: Path) -> None:
    code, report = run(tmp_path, "--runs", "1", "--gate")
    assert code == 1
    failed = [check["metric"] for check in report["gate"]["checks"] if not check["passed"]]
    assert failed == ["faithfulness"]


def test_no_gate_section_without_the_flag(judge_llm: FakeLLM, tmp_path: Path) -> None:
    _, report = run(tmp_path, "--runs", "1")
    assert "gate" not in report


def test_table_shows_mean_and_spread_and_dashes_for_unscored() -> None:
    report = {
        "system": "scripted",
        "runs": 3,
        "k": 5,
        "summary": {
            "overall": {"correctness": {"mean": 0.5, "spread": 0.25, "scored": 3}},
            "by_tag": {},
            "by_language": {"en": {"recall@k": {"mean": 1.0, "spread": 0.0, "scored": 3}}},
        },
        "not_yet_runnable": {"by_tag": {}},
        "judge": {
            "model": "m",
            "cost_usd": 0.5,
            "calibration": CALIBRATION_STATUS,
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_write_tokens": 0,
                "cache_read_tokens": 300,
            },
        },
    }
    lines = format_table(report).splitlines()
    overall = next(line for line in lines if line.startswith("overall"))
    assert overall.split() == ["overall", "-", "-", "-", "-", "-", "0.50±0.25", "-"]
    assert next(line for line in lines if line.startswith("lang: en")).split()[2] == "1.00±0.00"
    assert "Judge: m, $0.5000, 1,500 tokens." in format_table(report)


def test_report_records_the_creation_time(judge_llm: FakeLLM, tmp_path: Path) -> None:
    before = datetime.now(UTC)
    _, report = run(tmp_path, "--runs", "1")
    assert datetime.fromisoformat(report["created_at"]) >= before
