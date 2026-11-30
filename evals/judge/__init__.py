"""LLM judge for generation and context metrics.

Four metrics, each one structured call through `LLMClient.complete_structured`:

- faithfulness (question, answer, context): the answer is split into claims and each claim
  is checked against the retrieved context. Score: supported claims / all claims. An answer
  with no claims (for example "I don't know") has no score.
- answer relevancy (question, answer): does the answer respond to the question asked.
- correctness (question, answer, reference): does the answer agree with the reference.
- context recall (question, reference, context): the reference is split into statements
  and each is checked against the retrieved context. Score: attributed / all statements.

Every verdict is a label, never a number the model picks: a label per claim or statement,
or one label per answer for relevancy and correctness ("correct", "partially_correct",
"incorrect" score 1, 0.5, 0). Labels are what humans label too, so judge-human agreement
can be measured per label (calibration tooling, later).

Prompts live in `prompts/<metric>.md`. A prompt's version is a hash of its text, recorded
on every result, so a changed prompt can't be mistaken for the old one.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from core.llm import LLMClient, LLMResponse, Message, StructuredResponse, TextPart, TokenUsage

PROMPTS_DIR = Path(__file__).parent / "prompts"


class Metric(StrEnum):
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CORRECTNESS = "correctness"
    CONTEXT_RECALL = "context_recall"


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimVerdict(_Verdict):
    claim: str
    # Asked for before the label, so the label follows from the quoted evidence.
    evidence: str
    verdict: Literal["supported", "unsupported"]


class FaithfulnessVerdict(_Verdict):
    claims: list[ClaimVerdict]


class StatementVerdict(_Verdict):
    statement: str
    evidence: str
    verdict: Literal["attributed", "not_attributed"]


class ContextRecallVerdict(_Verdict):
    statements: list[StatementVerdict]


class CorrectnessVerdict(_Verdict):
    reason: str
    verdict: Literal["correct", "partially_correct", "incorrect"]


class AnswerRelevancyVerdict(_Verdict):
    reason: str
    verdict: Literal["relevant", "partially_relevant", "irrelevant"]


_GRADED: Mapping[str, float] = {
    "correct": 1.0,
    "partially_correct": 0.5,
    "incorrect": 0.0,
    "relevant": 1.0,
    "partially_relevant": 0.5,
    "irrelevant": 0.0,
}


@dataclass(frozen=True)
class Prompt:
    metric: Metric
    text: str
    # First 12 hex digits of the SHA-256 of the prompt text.
    version: str


def load_prompt(metric: Metric) -> Prompt:
    text = (PROMPTS_DIR / f"{metric.value}.md").read_text(encoding="utf-8")
    return Prompt(metric=metric, text=text, version=hashlib.sha256(text.encode()).hexdigest()[:12])


@dataclass(frozen=True)
class JudgeResult:
    metric: Metric
    # None when the metric doesn't apply (an answer with no claims).
    score: float | None
    # One label per claim or statement, or a single label for graded metrics.
    labels: tuple[str, ...]
    verdict: BaseModel
    prompt_version: str
    model: str
    cost_usd: float
    usage: TokenUsage


class Judge:
    def __init__(self, llm: LLMClient, *, max_tokens: int = 16000) -> None:
        self._llm = llm
        self._max_tokens = max_tokens
        self._prompts = {metric: load_prompt(metric) for metric in Metric}

    def prompt_versions(self) -> dict[Metric, str]:
        return {metric: prompt.version for metric, prompt in self._prompts.items()}

    async def faithfulness(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> JudgeResult:
        user = _sections(question=question, context=contexts, answer=answer)
        reply = await self._ask(Metric.FAITHFULNESS, user, FaithfulnessVerdict)
        labels = tuple(claim.verdict for claim in reply.value.claims)
        return self._result(Metric.FAITHFULNESS, reply, labels, _share(labels, "supported"))

    async def answer_relevancy(self, question: str, answer: str) -> JudgeResult:
        user = _sections(question=question, answer=answer)
        reply = await self._ask(Metric.ANSWER_RELEVANCY, user, AnswerRelevancyVerdict)
        label = reply.value.verdict
        return self._result(Metric.ANSWER_RELEVANCY, reply, (label,), _GRADED[label])

    async def correctness(self, question: str, answer: str, reference: str) -> JudgeResult:
        user = _sections(question=question, reference_answer=reference, answer=answer)
        reply = await self._ask(Metric.CORRECTNESS, user, CorrectnessVerdict)
        label = reply.value.verdict
        return self._result(Metric.CORRECTNESS, reply, (label,), _GRADED[label])

    async def context_recall(
        self, question: str, reference: str, contexts: Sequence[str]
    ) -> JudgeResult:
        user = _sections(question=question, reference_answer=reference, context=contexts)
        reply = await self._ask(Metric.CONTEXT_RECALL, user, ContextRecallVerdict)
        labels = tuple(statement.verdict for statement in reply.value.statements)
        return self._result(Metric.CONTEXT_RECALL, reply, labels, _share(labels, "attributed"))

    async def _ask[V: BaseModel](
        self, metric: Metric, user: str, verdict_type: type[V]
    ) -> StructuredResponse[V]:
        return await self._llm.complete_structured(
            [Message(role="user", content=user)],
            verdict_type,
            # The instructions are the same for every case of a metric, so cache them.
            system=[TextPart(self._prompts[metric].text, cache=True)],
            max_tokens=self._max_tokens,
        )

    def _result(
        self,
        metric: Metric,
        reply: StructuredResponse[BaseModel],
        labels: tuple[str, ...],
        score: float | None,
    ) -> JudgeResult:
        response: LLMResponse = reply.response
        return JudgeResult(
            metric=metric,
            score=score,
            labels=labels,
            verdict=reply.value,
            prompt_version=self._prompts[metric].version,
            model=response.model,
            cost_usd=response.cost_usd,
            usage=response.usage,
        )


def _share(labels: tuple[str, ...], positive: str) -> float | None:
    if not labels:
        return None
    return sum(label == positive for label in labels) / len(labels)


def _sections(**fields: str | Sequence[str]) -> str:
    """The case as tagged sections, in a fixed order; context passages are numbered."""
    parts = []
    for name, value in fields.items():
        if isinstance(value, str):
            parts.append(f"<{name}>\n{value}\n</{name}>")
        elif value:
            passages = "\n".join(
                f'<passage index="{i}">\n{text}\n</passage>' for i, text in enumerate(value, 1)
            )
            parts.append(f"<{name}>\n{passages}\n</{name}>")
        else:
            parts.append(f"<{name}>\n(no passages were retrieved)\n</{name}>")
    return "\n\n".join(parts)
