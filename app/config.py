"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    max_llm_parse_jobs: int = 500
    max_ingest_jobs: int = 80
    api_base_url: str = "http://localhost:8000"
    admin_api_key: str = ""
    rate_limit_chat_per_hour: int = 20
    rate_limit_resume_per_hour: int = 5
    rate_limit_guest_per_hour: int = 10
    max_llm_calls_per_day: int = 200
    extra_greenhouse_companies: tuple[str, ...] = ()
    extra_lever_companies: tuple[str, ...] = ()
    extra_ashby_companies: tuple[str, ...] = ()
    extra_smartrecruiters_companies: tuple[str, ...] = ()
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_country: str = "in"
    adzuna_query: str = "software engineer developer"
    cors_origins: tuple[str, ...] = ("*",)


def _parse_csv_env(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings from environment variables."""
    database_url = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(PROJECT_ROOT / 'skillsignal_local.db').as_posix()}",
    )
    # Normalize postgres:// to postgresql+psycopg:// for SQLAlchemy 2
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql+psycopg://", 1)
    elif database_url.startswith("postgresql://") and "+psycopg" not in database_url:
        database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)

    llm_api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    )

    llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not llm_provider:
        if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            llm_provider = "anthropic"
        elif llm_api_key:
            llm_provider = "openai"
        else:
            llm_provider = "mock"

    llm_base_url = os.getenv("LLM_BASE_URL", "").strip()
    embedding_base_url = os.getenv("EMBEDDING_BASE_URL", "").strip()
    embedding_api_key = os.getenv("EMBEDDING_API_KEY", "").strip() or llm_api_key

    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "").strip().lower()
    if not embedding_provider:
        embedding_provider = "openai" if (llm_api_key and llm_provider == "openai") else "local"

    embedding_dim = int(
        os.getenv("EMBEDDING_DIM", "384" if embedding_provider in ("local", "sentence_transformers") else "1536")
    )

    return Settings(
        database_url=database_url,
        llm_provider=llm_provider,
        llm_api_key=llm_api_key,
        llm_model=os.getenv(
            "LLM_MODEL",
            "claude-3-5-sonnet-latest" if llm_provider == "anthropic" else "gpt-4o-mini",
        ),
        llm_base_url=llm_base_url,
        embedding_provider=embedding_provider,
        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            "all-MiniLM-L6-v2" if embedding_provider == "sentence_transformers" else "text-embedding-3-small",
        ),
        embedding_dim=embedding_dim,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
        max_llm_parse_jobs=int(os.getenv("MAX_LLM_PARSE_JOBS", "500")),
        max_ingest_jobs=int(os.getenv("MAX_INGEST_JOBS", "80")),
        api_base_url=os.getenv("API_BASE_URL", "http://localhost:8000"),
        admin_api_key=os.getenv("ADMIN_API_KEY", "").strip(),
        rate_limit_chat_per_hour=int(os.getenv("RATE_LIMIT_CHAT_PER_HOUR", "20")),
        rate_limit_resume_per_hour=int(os.getenv("RATE_LIMIT_RESUME_PER_HOUR", "5")),
        rate_limit_guest_per_hour=int(os.getenv("RATE_LIMIT_GUEST_PER_HOUR", "10")),
        max_llm_calls_per_day=int(os.getenv("MAX_LLM_CALLS_PER_DAY", "200")),
        extra_greenhouse_companies=_parse_csv_env("EXTRA_GREENHOUSE_COMPANIES"),
        extra_lever_companies=_parse_csv_env("EXTRA_LEVER_COMPANIES"),
        extra_ashby_companies=_parse_csv_env("EXTRA_ASHBY_COMPANIES"),
        extra_smartrecruiters_companies=_parse_csv_env("EXTRA_SMARTRECRUITERS_COMPANIES"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        adzuna_country=os.getenv("ADZUNA_COUNTRY", "in").strip().lower() or "in",
        adzuna_query=os.getenv("ADZUNA_QUERY", "software engineer developer").strip() or "software engineer developer",
        cors_origins=_parse_csv_env("CORS_ORIGINS") or ("*",),
    )


def clear_settings_cache() -> None:
    """Reset cached settings (useful in tests when env vars change)."""
    get_settings.cache_clear()
