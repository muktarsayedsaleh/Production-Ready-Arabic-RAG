"""Runs the golden cases against a `RagSystem` and scores them.

Each case runs `runs` times. In every run the system retrieves and answers, retrieval is
scored against the case's source documents, and the answer is scored by the judge:

- cases expecting an answer: recall@k, precision@k, MRR, faithfulness, answer relevancy,
  correctness, context recall.
- cases expecting abstention: faithfulness and answer relevancy (an answer that only says
  it doesn't know has no claims, so faithfulness has no score).

Personal and leakage cases need permission-aware retrieval, which doesn't exist yet. They
are listed as not yet runnable, never silently dropped.

Scores are summarized per run first (the mean over the cases scored in that run), then
across runs: the reported mean is the mean of the run means and the spread is their
standard deviation, so the spread shows how much a result moves between runs.

Judge calls are counted against a spending cap. Once the judge cost reaches the cap no new
case starts; cases already in flight finish so their cost is counted, then the run stops
with `SpendingCapReached`. The overshoot is at most the judge calls of the in-flight cases.
"""

import asyncio
import statistics
from collections.abc import Awaitable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from core.llm import StructuredOutputError, TokenUsage
from evals.dataset import Case, Dataset, Expected, Language, Tag
from evals.judge import Judge, JudgeResult, Metric
from evals.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from evals.system import RagSystem

# Cases with these tags can't be scored until retrieval filters by caller (Phase C).
NOT_YET_RUNNABLE_TAGS = frozenset({Tag.PERSONAL, Tag.LEAKAGE})


class RetrievalMetric(StrEnum):
    RECALL = "recall@k"
    PRECISION = "precision@k"
    MRR = "mrr"


@dataclass(frozen=True)
class JudgeFailure:
    metric: Metric
    error: str
    cost_usd: float


@dataclass(frozen=True)
class CaseRun:
    case_id: str
    run: int
    retrieved_doc_ids: tuple[str, ...]
    answer: str
    # Every metric that applies to the case. None: the metric applied but gave no score
    # (no claims to check, or the judge call failed).
    scores: Mapping[str, float | None]
    judge_results: tuple[JudgeResult, ...]
    judge_failures: tuple[JudgeFailure, ...] = ()


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    # Standard deviation of the per-run means; 0 with a single run.
    spread: float
    # Case runs that produced a score.
    scored: int


@dataclass(frozen=True)
class Summary:
    overall: dict[str, MetricSummary]
    by_tag: dict[Tag, dict[str, MetricSummary]]
    by_language: dict[Language, dict[str, MetricSummary]]


@dataclass
class _Spend:
    cost_usd: float = 0.0
    usage: TokenUsage = field(default_factory=TokenUsage)

    def add(self, cost_usd: float, usage: TokenUsage) -> None:
        self.cost_usd += cost_usd
        self.usage = _add_usage(self.usage, usage)


@dataclass(frozen=True)
class EvalResult:
    system: str
    runs: int
    k: int
    case_runs: tuple[CaseRun, ...]
    not_yet_runnable: tuple[str, ...]
    judge_cost_usd: float
    judge_usage: TokenUsage
    prompt_versions: Mapping[Metric, str]


class SpendingCapReached(Exception):
    def __init__(self, spent_usd: float, cap_usd: float, completed: int) -> None:
        self.spent_usd = spent_usd
        self.cap_usd = cap_usd
        self.completed = completed
        super().__init__(
            f"judge spending reached ${spent_usd:.4f}, cap is ${cap_usd:.4f}; "
            f"stopped after {completed} case runs. Raise EVAL_MAX_COST_USD or run fewer cases."
        )


def is_runnable(case: Case) -> bool:
    return not case.tags & NOT_YET_RUNNABLE_TAGS


async def run_eval(
    system: RagSystem,
    judge: Judge,
    dataset: Dataset,
    *,
    runs: int,
    max_cost_usd: float,
    k: int = 5,
    concurrency: int = 4,
) -> EvalResult:
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    runnable = [case for case in dataset.cases if is_runnable(case)]
    spend = _Spend()
    limit = asyncio.Semaphore(concurrency)

    async def one(case: Case, run: int) -> CaseRun | None:
        async with limit:
            if spend.cost_usd >= max_cost_usd:
                return None
            return await _run_case(system, judge, case, run, k, spend)

    outcomes = await asyncio.gather(
        *(one(case, run) for run in range(1, runs + 1) for case in runnable)
    )
    case_runs = tuple(outcome for outcome in outcomes if outcome is not None)
    if len(case_runs) < len(outcomes):
        raise SpendingCapReached(spend.cost_usd, max_cost_usd, len(case_runs))

    return EvalResult(
        system=system.name,
        runs=runs,
        k=k,
        case_runs=case_runs,
        not_yet_runnable=tuple(case.id for case in dataset.cases if not is_runnable(case)),
        judge_cost_usd=spend.cost_usd,
        judge_usage=spend.usage,
        prompt_versions=judge.prompt_versions(),
    )


async def _run_case(
    system: RagSystem, judge: Judge, case: Case, run: int, k: int, spend: _Spend
) -> CaseRun:
    chunks = await system.retrieve(case.question, case.caller)
    answer = await system.answer(case.question, chunks)
    doc_ids = tuple(chunk.doc_id for chunk in chunks)
    contexts = [chunk.text for chunk in chunks]

    scores: dict[str, float | None] = {}
    if case.source_doc_ids:
        scores[RetrievalMetric.RECALL] = recall_at_k(doc_ids, case.source_doc_ids, k)
        scores[RetrievalMetric.PRECISION] = precision_at_k(doc_ids, case.source_doc_ids, k)
        scores[RetrievalMetric.MRR] = reciprocal_rank(doc_ids, case.source_doc_ids)

    calls: dict[Metric, Awaitable[JudgeResult]] = {
        Metric.FAITHFULNESS: judge.faithfulness(case.question, answer, contexts),
        Metric.ANSWER_RELEVANCY: judge.answer_relevancy(case.question, answer),
    }
    if case.expected is Expected.ANSWER and case.reference_answer is not None:
        reference = case.reference_answer
        calls[Metric.CORRECTNESS] = judge.correctness(case.question, answer, reference)
        calls[Metric.CONTEXT_RECALL] = judge.context_recall(case.question, reference, contexts)

    replies = await asyncio.gather(*calls.values(), return_exceptions=True)
    results: list[JudgeResult] = []
    failures: list[JudgeFailure] = []
    for metric, reply in zip(calls, replies, strict=True):
        if isinstance(reply, JudgeResult):
            spend.add(reply.cost_usd, reply.usage)
            results.append(reply)
            scores[metric] = reply.score
        elif isinstance(reply, StructuredOutputError):
            spend.add(reply.response.cost_usd, reply.response.usage)
            failures.append(JudgeFailure(metric, str(reply), reply.response.cost_usd))
            scores[metric] = None
        else:
            # Anything else (network, auth, a bug) stops the run rather than being scored.
            raise reply

    return CaseRun(
        case_id=case.id,
        run=run,
        retrieved_doc_ids=doc_ids,
        answer=answer,
        scores=scores,
        judge_results=tuple(results),
        judge_failures=tuple(failures),
    )


def summarize(result: EvalResult, cases: Iterable[Case]) -> Summary:
    by_id = {case.id: case for case in cases}
    case_runs = result.case_runs

    def group(selected: Sequence[CaseRun]) -> dict[str, MetricSummary]:
        return _summarize_metrics(selected, result.runs)

    return Summary(
        overall=group(case_runs),
        by_tag={
            tag: group([cr for cr in case_runs if tag in by_id[cr.case_id].tags])
            for tag in Tag
            if any(tag in by_id[cr.case_id].tags for cr in case_runs)
        },
        by_language={
            language: group([cr for cr in case_runs if by_id[cr.case_id].language is language])
            for language in Language
            if any(by_id[cr.case_id].language is language for cr in case_runs)
        },
    )


def _summarize_metrics(case_runs: Sequence[CaseRun], runs: int) -> dict[str, MetricSummary]:
    metrics = [*RetrievalMetric, *Metric]
    summary = {}
    for metric in metrics:
        run_means = []
        scored = 0
        for run in range(1, runs + 1):
            scores = [
                score
                for cr in case_runs
                if cr.run == run and (score := cr.scores.get(metric)) is not None
            ]
            scored += len(scores)
            if scores:
                run_means.append(statistics.fmean(scores))
        if run_means:
            spread = statistics.stdev(run_means) if len(run_means) > 1 else 0.0
            summary[str(metric)] = MetricSummary(statistics.fmean(run_means), spread, scored)
    return summary


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cache_write_tokens=a.cache_write_tokens + b.cache_write_tokens,
        cache_read_tokens=a.cache_read_tokens + b.cache_read_tokens,
    )
