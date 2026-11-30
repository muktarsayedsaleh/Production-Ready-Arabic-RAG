"""A fake LLM for the judge: canned verdicts, fixed cost and tokens per call."""

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from core.llm import Content, LLMClient, LLMResponse, Message, TokenUsage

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
