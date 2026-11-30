import asyncio
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.llm import Content, LLMClient, LLMResponse, Message, TokenUsage
from evals.dataset import Caller, Case, Dataset, Document, Expected, Language, Tag
from evals.judge import Judge, Metric
from evals.runner import (
    EvalResult,
    RetrievalMetric,
    SpendingCapReached,
    run_eval,
    summarize,
)
from evals.system import ScriptedSystem

CALL_COST = 0.01


class FakeLLM(LLMClient):
    """Replies with a fixed verdict per verdict type; correctness follows a script."""

    def __init__(self, correctness: Sequence[str] = ("correct",)) -> None:
        self.correctness = list(correctness)
        self.calls = 0

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: Content | None = None,
        max_tokens: int = 16000,
        output_type: type[BaseModel] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        assert output_type is not None
        replies: dict[str, dict[str, Any]] = {
            "FaithfulnessVerdict": {"claims": []},
            "AnswerRelevancyVerdict": {"reason": "r", "verdict": "relevant"},
            "ContextRecallVerdict": {
                "statements": [{"statement": "s", "evidence": "e", "verdict": "attributed"}]
            },
        }
        reply = replies.get(output_type.__name__, {})
        if output_type.__name__ == "CorrectnessVerdict":
            label = self.correctness.pop(0) if len(self.correctness) > 1 else self.correctness[0]
            reply = {"reason": "r", "verdict": label}
        return LLMResponse(
            text=json.dumps(reply),
            stop_reason="end",
            usage=TokenUsage(input_tokens=10, output_tokens=2, cache_read_tokens=5),
            cost_usd=CALL_COST,
            model="judge-model",
        )


def document(doc_id: str, **fields: object) -> Document:
    return Document.model_validate(
        {
            "id": doc_id,
            "title": doc_id,
            "language": "ar",
            "path": f"{doc_id}.md",
            "license": "CC0-1.0",
            "version_date": "2026-01-01",
            **fields,
        }
    )


ANSWER_CASE = Case(
    id="answer",
    question="كم البدل؟",
    language=Language.AR,
    reference_answer="450 ريالًا",
    source_doc_ids=("doc-a",),
    tags=frozenset({Tag.PARAPHRASE}),
)
ABSTAIN_CASE = Case(
    id="abstain",
    question="Unknown?",
    language=Language.EN,
    expected=Expected.ABSTAIN,
    tags=frozenset({Tag.UNANSWERABLE}),
)
LEAKAGE_CASE = Case(
    id="leak",
    question="What is in doc b?",
    language=Language.EN,
    expected=Expected.ABSTAIN,
    forbidden_doc_ids=("doc-b",),
    tags=frozenset({Tag.LEAKAGE}),
    caller=Caller(user="u-omar"),
)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "doc-a.md").write_text("البدل 450 ريالًا", encoding="utf-8")
    (tmp_path / "doc-b.md").write_text("secret", encoding="utf-8")
    return tmp_path


def dataset(*cases: Case) -> Dataset:
    documents = {"doc-a": document("doc-a"), "doc-b": document("doc-b", acl={"groups": ["hr"]})}
    return Dataset(documents=documents, cases=list(cases))


def evaluate(
    corpus: Path, llm: FakeLLM, *cases: Case, runs: int = 1, cap: float = 100.0
) -> EvalResult:
    data = dataset(*cases)
    return asyncio.run(
        run_eval(
            ScriptedSystem(data, corpus),
            Judge(llm),
            data,
            runs=runs,
            max_cost_usd=cap,
            concurrency=1,
        )
    )


def test_scores_every_metric_that_applies(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(), ANSWER_CASE, ABSTAIN_CASE)
    answer, abstain = result.case_runs
    assert answer.retrieved_doc_ids == ("doc-a",)
    assert answer.answer == "450 ريالًا"
    assert answer.scores == {
        RetrievalMetric.RECALL: 1.0,
        RetrievalMetric.PRECISION: 0.2,
        RetrievalMetric.MRR: 1.0,
        Metric.FAITHFULNESS: None,
        Metric.ANSWER_RELEVANCY: 1.0,
        Metric.CORRECTNESS: 1.0,
        Metric.CONTEXT_RECALL: 1.0,
    }
    # No reference and no source documents: only the answer-only judge metrics apply.
    assert abstain.retrieved_doc_ids == ()
    assert abstain.scores == {Metric.FAITHFULNESS: None, Metric.ANSWER_RELEVANCY: 1.0}


def test_personal_and_leakage_cases_are_listed_not_run(corpus: Path) -> None:
    llm = FakeLLM()
    result = evaluate(corpus, llm, ANSWER_CASE, LEAKAGE_CASE)
    assert result.not_yet_runnable == ("leak",)
    assert [cr.case_id for cr in result.case_runs] == ["answer"]
    assert llm.calls == 4


def test_runs_every_case_n_times(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(), ANSWER_CASE, ABSTAIN_CASE, runs=3)
    assert [(cr.case_id, cr.run) for cr in result.case_runs] == [
        ("answer", 1),
        ("abstain", 1),
        ("answer", 2),
        ("abstain", 2),
        ("answer", 3),
        ("abstain", 3),
    ]


def test_totals_judge_cost_and_tokens(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(), ANSWER_CASE, ABSTAIN_CASE, runs=2)
    calls = 2 * (4 + 2)
    assert result.judge_cost_usd == pytest.approx(calls * CALL_COST)
    assert result.judge_usage == TokenUsage(
        input_tokens=10 * calls, output_tokens=2 * calls, cache_read_tokens=5 * calls
    )
    assert result.system == "scripted"
    assert set(result.prompt_versions) == set(Metric)


def test_summary_is_mean_and_spread_of_the_run_means(corpus: Path) -> None:
    llm = FakeLLM(correctness=["correct", "partially_correct", "incorrect"])
    result = evaluate(corpus, llm, ANSWER_CASE, ABSTAIN_CASE, runs=3)
    summary = summarize(result, [ANSWER_CASE, ABSTAIN_CASE])

    correctness = summary.overall[Metric.CORRECTNESS]
    assert correctness.mean == pytest.approx(0.5)
    assert correctness.spread == pytest.approx(statistics.stdev([1.0, 0.5, 0.0]))
    assert correctness.scored == 3
    # Faithfulness never produced a score (no claims), so it isn't summarized.
    assert Metric.FAITHFULNESS not in summary.overall
    assert summary.overall[Metric.ANSWER_RELEVANCY].scored == 6


def test_summary_breaks_down_by_tag_and_language(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(), ANSWER_CASE, ABSTAIN_CASE)
    summary = summarize(result, [ANSWER_CASE, ABSTAIN_CASE])
    assert set(summary.by_tag) == {Tag.PARAPHRASE, Tag.UNANSWERABLE}
    assert RetrievalMetric.RECALL in summary.by_tag[Tag.PARAPHRASE]
    assert RetrievalMetric.RECALL not in summary.by_tag[Tag.UNANSWERABLE]
    assert set(summary.by_language) == {Language.AR, Language.EN}
    assert summary.by_language[Language.EN][Metric.ANSWER_RELEVANCY].mean == 1.0


def test_single_run_has_zero_spread(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(), ANSWER_CASE)
    assert summarize(result, [ANSWER_CASE]).overall[Metric.CORRECTNESS].spread == 0.0


def test_spending_cap_stops_the_run(corpus: Path) -> None:
    llm = FakeLLM()
    # Each run of the answer case makes 4 calls (0.04). After run 1 the spend is under the
    # cap, so run 2 starts; after run 2 it is over, so run 3 never starts.
    with pytest.raises(SpendingCapReached, match="EVAL_MAX_COST_USD") as error:
        evaluate(corpus, llm, ANSWER_CASE, runs=3, cap=0.05)
    assert error.value.completed == 2
    assert error.value.spent_usd == pytest.approx(0.08)
    assert llm.calls == 8


def test_failed_judge_call_is_recorded_and_its_cost_counted(corpus: Path) -> None:
    result = evaluate(corpus, FakeLLM(correctness=["mostly_correct"]), ANSWER_CASE)
    (case_run,) = result.case_runs
    assert case_run.scores[Metric.CORRECTNESS] is None
    (failure,) = case_run.judge_failures
    assert failure.metric is Metric.CORRECTNESS
    assert failure.cost_usd == CALL_COST
    assert result.judge_cost_usd == pytest.approx(4 * CALL_COST)


def test_other_errors_stop_the_run(corpus: Path) -> None:
    class Broken(FakeLLM):
        async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        evaluate(corpus, Broken(), ANSWER_CASE)


def test_runs_must_be_positive(corpus: Path) -> None:
    with pytest.raises(ValueError, match="runs"):
        evaluate(corpus, FakeLLM(), ANSWER_CASE, runs=0)
