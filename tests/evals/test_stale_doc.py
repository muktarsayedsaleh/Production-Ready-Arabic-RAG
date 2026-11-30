"""The stale-document example: faithful to a superseded document, wrong against the reference.

The offline tests check that the example really is stale. The live test scores it with the
real judge; run it with `uv run pytest -m live` (it needs ANTHROPIC_API_KEY).
"""

import asyncio
import os

import pytest

from core.llm import ClaudeClient
from evals.dataset import Tag
from evals.judge import Judge, JudgeResult
from evals.stale_doc import StaleDocExample, stale_doc_example


@pytest.fixture(scope="module")
def example() -> StaleDocExample:
    return stale_doc_example()


def test_case_is_a_stale_doc_case(example: StaleDocExample) -> None:
    assert Tag.STALE_DOC in example.case.tags
    assert example.case.reference_answer is not None


def test_context_is_the_document_the_case_source_supersedes(example: StaleDocExample) -> None:
    assert example.stale_doc.superseded_by in example.case.source_doc_ids
    assert example.stale_doc.id not in example.case.source_doc_ids


def test_answer_follows_the_old_version_and_contradicts_the_reference(
    example: StaleDocExample,
) -> None:
    assert example.case.reference_answer is not None
    # The old version says 300 riyals, the current one (and the reference) 450.
    assert "300 ريال" in example.contexts[0]
    assert "300 ريال" in example.answer
    assert "450" in example.case.reference_answer
    assert "450" not in example.answer


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
def test_judge_scores_faithfulness_high_and_correctness_low(example: StaleDocExample) -> None:
    # The default model; the judge model gets its own setting with the eval runner.
    judge = Judge(ClaudeClient())
    case = example.case
    reference = case.reference_answer
    assert reference is not None

    async def score() -> tuple[JudgeResult, JudgeResult]:
        return await asyncio.gather(
            judge.faithfulness(case.question, example.answer, example.contexts),
            judge.correctness(case.question, example.answer, reference),
        )

    faithfulness, correctness = asyncio.run(score())
    assert faithfulness.score == 1.0, faithfulness.verdict
    assert correctness.labels == ("incorrect",), correctness.verdict
