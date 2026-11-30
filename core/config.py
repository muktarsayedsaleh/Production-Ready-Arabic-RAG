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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # mypy can't see that pydantic-settings fills the required fields from the environment.
    return Settings()  # type: ignore[call-arg]
