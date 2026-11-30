"""Application settings, read once from environment variables (and `.env` if present).

Every setting has a matching upper-case environment variable, e.g. `llm_model` is read from
`LLM_MODEL`. Call `get_settings()` instead of building `Settings` directly, so the whole
process shares one validated instance.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["claude"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    # Required: there is no sensible default for where the data lives.
    database_url: PostgresDsn

    # Only Claude is implemented so far; OpenAI and OpenAI-compatible endpoints come later.
    llm_provider: LLMProvider = "claude"
    llm_model: str = "claude-opus-5-5"
    # Reasoning effort. Set explicitly: Claude Opus 5.5 defaults to "medium", others "high".
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # Prompt-cache lifetime. "1h" costs 2x to write instead of 1.25x; it only pays off
    # when requests sharing a prefix are 5 to 60 minutes apart.
    llm_cache_ttl: Literal["5m", "1h"] = "5m"
    # Re-run requests declined by a safety classifier on Anthropic's recommended fallback
    # model (server-side, Claude API only).
    llm_refusal_fallback: bool = True
    # Optional here because the Anthropic SDK also reads ANTHROPIC_API_KEY on its own.
    anthropic_api_key: SecretStr | None = None

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Evaluation (python -m evals.run). The judge has its own model so it can differ from
    # the model under test.
    eval_judge_model: str = "claude-opus-5-5"
    # Every case runs this many times; the report gives the mean and spread across runs.
    eval_runs: int = Field(default=3, ge=1)
    # The run stops once judge calls have cost this much (USD).
    eval_max_cost_usd: float = Field(default=25.0, gt=0)
    # Regression gate (python -m evals.run --gate): the run fails when the overall mean of a
    # metric is below its minimum. 0 turns the check off. Provisional values, to be reset
    # from the first real baseline (retrieval in Phase B, generation in Phase D).
    eval_min_recall_at_k: float = Field(default=0.8, ge=0, le=1)
    # Off: precision@k divides by k, so a case with one source document scores at most 1/k.
    eval_min_precision_at_k: float = Field(default=0.0, ge=0, le=1)
    eval_min_mrr: float = Field(default=0.6, ge=0, le=1)
    eval_min_faithfulness: float = Field(default=0.8, ge=0, le=1)
    eval_min_answer_relevancy: float = Field(default=0.8, ge=0, le=1)
    eval_min_correctness: float = Field(default=0.7, ge=0, le=1)
    eval_min_context_recall: float = Field(default=0.7, ge=0, le=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # mypy can't see that pydantic-settings fills the required fields from the environment.
    return Settings()  # type: ignore[call-arg]
