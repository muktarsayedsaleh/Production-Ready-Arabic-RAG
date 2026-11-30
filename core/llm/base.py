"""Provider-agnostic interface for one model call.

RAG generation is a single request and response: a system prompt, the retrieved context
and the question go in, an answer comes out. There is no tool use here, so the types are
smaller than in Production-Ready-Claude-Agent.

Prompt caching is expressed as a hint (`TextPart.cache`) so callers don't depend on one
provider. Providers that cache explicitly (Claude) place a cache breakpoint after a
marked part; providers that cache automatically or not at all ignore the hint.

Structured output is expressed as a pydantic model (`output_type`). Providers that can
constrain decoding to a JSON schema (Claude) do so; `complete_structured` validates the
reply against the model either way, so a provider without that feature still fails loudly
instead of returning unparsed text.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ValidationError

from core.errors import TransientError

Role = Literal["user", "assistant"]

# Why the model stopped. "refusal" means a safety classifier declined the request (after
# any fallback the provider ran); callers must not treat its text as an answer.
StopReason = Literal["end", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class TextPart:
    text: str
    # Ask the provider to cache the prompt up to and including this part. Only mark parts
    # that are identical across requests (system prompt, instructions, a fixed document
    # set); marking per-request content pays the cache-write premium for nothing.
    cache: bool = False


Content = str | Sequence[TextPart]


@dataclass(frozen=True)
class Message:
    role: Role
    content: Content


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one call, summed over every attempt the provider billed."""

    input_tokens: int = 0  # uncached input only
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens


@dataclass(frozen=True)
class LLMResponse:
    text: str
    stop_reason: StopReason
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    # The model that produced `text`. Differs from the requested model when a provider-side
    # fallback served the request.
    model: str = ""
    served_by_fallback: bool = False
    # Provider category for a refusal (e.g. "cyber"), when one is given.
    refusal_category: str | None = None
    # Models that were billed for this call but have no entry in the pricing table. When
    # non-empty, `cost_usd` is a lower bound, not the full cost.
    unpriced_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructuredResponse[M: BaseModel]:
    value: M
    response: LLMResponse


class TransientLLMError(TransientError):
    """A failure worth retrying later: rate limits, overload, timeouts, connection errors."""


class StructuredOutputError(Exception):
    """The reply to a structured request is not a valid instance of the requested model.

    Raised on a refusal, a reply cut off by max_tokens, or JSON that fails validation. The
    response is attached so its cost is still counted.
    """

    def __init__(self, message: str, response: LLMResponse) -> None:
        super().__init__(message)
        self.response = response


class LLMClient(ABC):
    """One model call. Implementations must be safe to share across concurrent requests."""

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: Content | None = None,
        max_tokens: int = 16000,
        output_type: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """One call. With `output_type`, ask the provider for JSON matching its schema."""

    async def complete_structured[M: BaseModel](
        self,
        messages: Sequence[Message],
        output_type: type[M],
        *,
        system: Content | None = None,
        max_tokens: int = 16000,
    ) -> StructuredResponse[M]:
        """One call whose reply is parsed and validated as `output_type`."""
        response = await self.complete(
            messages, system=system, max_tokens=max_tokens, output_type=output_type
        )
        if response.stop_reason != "end":
            raise StructuredOutputError(
                f"no structured reply: stop reason {response.stop_reason!r}", response
            )
        try:
            value = output_type.model_validate_json(response.text)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"reply is not a valid {output_type.__name__}: {exc}", response
            ) from exc
        return StructuredResponse(value=value, response=response)
