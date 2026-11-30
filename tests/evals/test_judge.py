import asyncio
import hashlib
import json
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from core.llm import (
    Content,
    LLMClient,
    LLMResponse,
    Message,
    StopReason,
    StructuredOutputError,
    TextPart,
    TokenUsage,
)
from evals.judge import PROMPTS_DIR, Judge, JudgeResult, Metric, load_prompt


class FakeLLM(LLMClient):
    """Returns canned replies in order and records each request."""

    def __init__(self, *replies: Any, stop_reason: StopReason = "end") -> None:
        self.replies = list(replies)
        self.stop_reason = stop_reason
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: Content | None = None,
        max_tokens: int = 16000,
        output_type: type[BaseModel] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "system": system, "output_type": output_type})
        reply = self.replies.pop(0)
        return LLMResponse(
            text=reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False),
            stop_reason=self.stop_reason,
            usage=TokenUsage(input_tokens=900, output_tokens=100),
            cost_usd=0.0056,
            model="judge-model",
        )


def run(coro: Any) -> JudgeResult:
    result: JudgeResult = asyncio.run(coro)
    return result


def user_text(llm: FakeLLM) -> str:
    content = llm.calls[0]["messages"][0].content
    assert isinstance(content, str)
    return content


def test_faithfulness_scores_the_share_of_supported_claims() -> None:
    llm = FakeLLM(
        {
            "claims": [
                {"claim": "طول الشبكة 176 كم", "evidence": "176 كيلومتر", "verdict": "supported"},
                {"claim": "فيها ستة خطوط", "evidence": "ستة خطوط", "verdict": "supported"},
                {"claim": "افتُتحت عام 2020", "evidence": "", "verdict": "unsupported"},
            ]
        }
    )
    result = run(Judge(llm).faithfulness("كم طول المترو؟", "176 كم وستة خطوط، افتُتح 2020", ["نص"]))
    assert result.metric is Metric.FAITHFULNESS
    assert result.score == pytest.approx(2 / 3)
    assert result.labels == ("supported", "supported", "unsupported")


def test_faithfulness_has_no_score_without_claims() -> None:
    llm = FakeLLM({"claims": []})
    result = run(Judge(llm).faithfulness("سؤال", "لا أعرف.", ["نص"]))
    assert result.score is None
    assert result.labels == ()


def test_context_recall_scores_the_share_of_attributed_statements() -> None:
    llm = FakeLLM(
        {
            "statements": [
                {"statement": "a", "evidence": "a", "verdict": "attributed"},
                {"statement": "b", "evidence": "", "verdict": "not_attributed"},
            ]
        }
    )
    result = run(Judge(llm).context_recall("q", "a and b", ["a"]))
    assert result.score == 0.5
    assert result.labels == ("attributed", "not_attributed")


@pytest.mark.parametrize(
    ("label", "score"), [("correct", 1.0), ("partially_correct", 0.5), ("incorrect", 0.0)]
)
def test_correctness_grades(label: str, score: float) -> None:
    llm = FakeLLM({"reason": "r", "verdict": label})
    result = run(Judge(llm).correctness("q", "a", "reference"))
    assert (result.score, result.labels) == (score, (label,))


@pytest.mark.parametrize(
    ("label", "score"), [("relevant", 1.0), ("partially_relevant", 0.5), ("irrelevant", 0.0)]
)
def test_answer_relevancy_grades(label: str, score: float) -> None:
    llm = FakeLLM({"reason": "r", "verdict": label})
    result = run(Judge(llm).answer_relevancy("q", "a"))
    assert (result.score, result.labels) == (score, (label,))


def test_result_records_prompt_version_model_and_cost() -> None:
    llm = FakeLLM({"reason": "r", "verdict": "correct"})
    result = run(Judge(llm).correctness("q", "a", "reference"))
    text = (PROMPTS_DIR / "correctness.md").read_text(encoding="utf-8")
    assert result.prompt_version == hashlib.sha256(text.encode()).hexdigest()[:12]
    assert result.model == "judge-model"
    assert result.cost_usd == 0.0056
    assert result.usage.input_tokens == 900


def test_sends_the_metric_prompt_cached_with_its_verdict_schema() -> None:
    llm = FakeLLM({"reason": "r", "verdict": "relevant"})
    run(Judge(llm).answer_relevancy("q", "a"))
    call = llm.calls[0]
    assert call["system"] == [TextPart(load_prompt(Metric.ANSWER_RELEVANCY).text, cache=True)]
    assert call["output_type"].__name__ == "AnswerRelevancyVerdict"


def test_case_is_sent_as_tagged_sections_with_numbered_passages() -> None:
    llm = FakeLLM({"claims": []})
    run(Judge(llm).faithfulness("ما عاصمة السعودية؟", "الرياض", ["الرياض عاصمة", "نص آخر"]))
    assert user_text(llm) == (
        "<question>\nما عاصمة السعودية؟\n</question>\n\n"
        "<context>\n"
        '<passage index="1">\nالرياض عاصمة\n</passage>\n'
        '<passage index="2">\nنص آخر\n</passage>\n'
        "</context>\n\n"
        "<answer>\nالرياض\n</answer>"
    )


def test_correctness_does_not_send_the_context() -> None:
    llm = FakeLLM({"reason": "r", "verdict": "correct"})
    run(Judge(llm).correctness("q", "a", "ref"))
    text = user_text(llm)
    assert "<reference_answer>\nref\n</reference_answer>" in text
    assert "<context>" not in text


def test_empty_context_is_stated_not_omitted() -> None:
    llm = FakeLLM({"statements": []})
    run(Judge(llm).context_recall("q", "ref", []))
    assert "<context>\n(no passages were retrieved)\n</context>" in user_text(llm)


def test_invalid_verdict_raises() -> None:
    llm = FakeLLM({"reason": "r", "verdict": "mostly_correct"})
    with pytest.raises(StructuredOutputError):
        run(Judge(llm).correctness("q", "a", "ref"))


def test_refused_verdict_raises() -> None:
    llm = FakeLLM({"reason": "r", "verdict": "correct"}, stop_reason="refusal")
    with pytest.raises(StructuredOutputError, match="refusal"):
        run(Judge(llm).correctness("q", "a", "ref"))


def test_every_metric_has_a_prompt() -> None:
    versions = Judge(FakeLLM()).prompt_versions()
    assert set(versions) == set(Metric)
    assert len(set(versions.values())) == len(Metric)


def test_concurrent_calls_keep_their_own_cost() -> None:
    class CostByCall(FakeLLM):
        async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            response = await super().complete(*args, **kwargs)
            call_number = len(self.calls)
            # The first call finishes last.
            await asyncio.sleep(0.01 if call_number == 1 else 0)
            return LLMResponse(
                text=response.text,
                stop_reason="end",
                cost_usd=float(call_number),
                model=response.model,
            )

    llm = CostByCall({"reason": "r", "verdict": "correct"}, {"reason": "r", "verdict": "relevant"})
    judge = Judge(llm)

    async def both() -> tuple[JudgeResult, JudgeResult]:
        return await asyncio.gather(
            judge.correctness("q", "a", "ref"), judge.answer_relevancy("q", "a")
        )

    first, second = asyncio.run(both())
    assert first.labels == ("correct",)
    assert second.labels == ("relevant",)
    assert (first.cost_usd, second.cost_usd) == (1.0, 2.0)
