import pytest
from pydantic import ValidationError

from core.config import Settings, get_settings

DB_URL = "postgresql://rag:rag@localhost:5432/rag"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DATABASE_URL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_EFFORT",
        "LLM_CACHE_TTL",
        "LLM_REFUSAL_FALLBACK",
        "ANTHROPIC_API_KEY",
        "LOG_LEVEL",
        "EVAL_JUDGE_MODEL",
        "EVAL_RUNS",
        "EVAL_MAX_COST_USD",
        "EVAL_MIN_RECALL_AT_K",
        "EVAL_MIN_PRECISION_AT_K",
        "EVAL_MIN_MRR",
        "EVAL_MIN_FAITHFULNESS",
        "EVAL_MIN_ANSWER_RELEVANCY",
        "EVAL_MIN_CORRECTNESS",
        "EVAL_MIN_CONTEXT_RECALL",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()


def load() -> Settings:
    # _env_file=None keeps a developer's local .env out of the tests.
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    settings = load()

    assert str(settings.database_url) == DB_URL
    assert settings.llm_provider == "claude"
    assert settings.llm_model == "claude-opus-5-5"
    assert settings.llm_effort == "medium"
    assert settings.llm_cache_ttl == "5m"
    assert settings.llm_refusal_fallback is True
    assert settings.anthropic_api_key is None
    assert settings.log_level == "INFO"
    assert settings.eval_judge_model == "claude-opus-5-5"
    assert settings.eval_runs == 3
    assert settings.eval_max_cost_usd == 25.0
    assert settings.eval_min_recall_at_k == 0.8
    assert settings.eval_min_precision_at_k == 0.0
    assert settings.eval_min_mrr == 0.6
    assert settings.eval_min_faithfulness == 0.8
    assert settings.eval_min_answer_relevancy == 0.8
    assert settings.eval_min_correctness == 0.7
    assert settings.eval_min_context_recall == 0.7


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_EFFORT", "high")
    monkeypatch.setenv("LLM_CACHE_TTL", "1h")
    monkeypatch.setenv("LLM_REFUSAL_FALLBACK", "false")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("EVAL_RUNS", "5")
    monkeypatch.setenv("EVAL_MAX_COST_USD", "2.5")
    monkeypatch.setenv("EVAL_MIN_CORRECTNESS", "0.9")

    settings = load()

    assert settings.llm_model == "claude-sonnet-5-5"
    assert settings.llm_effort == "high"
    assert settings.llm_cache_ttl == "1h"
    assert settings.llm_refusal_fallback is False
    assert settings.log_level == "DEBUG"
    assert settings.eval_judge_model == "claude-sonnet-5-5"
    assert settings.eval_runs == 5
    assert settings.eval_max_cost_usd == 2.5
    assert settings.eval_min_correctness == 0.9


def test_database_url_is_required() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        load()


def test_rejects_non_postgres_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "mysql://user:pass@localhost/db")

    with pytest.raises(ValidationError, match="database_url"):
        load()


def test_rejects_unknown_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    with pytest.raises(ValidationError, match="llm_provider"):
        load()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EVAL_RUNS", "0"),
        ("EVAL_MAX_COST_USD", "0"),
        ("EVAL_MIN_MRR", "-0.1"),
        ("EVAL_MIN_CORRECTNESS", "1.5"),
    ],
)
def test_rejects_out_of_range_eval_settings(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        load()


def test_api_key_is_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")

    settings = load()

    assert "sk-ant-secret" not in repr(settings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-secret"


def test_get_settings_returns_one_shared_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    assert get_settings() is get_settings()
