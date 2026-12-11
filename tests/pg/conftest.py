"""Pytest fixtures for real Postgres + pgvector integration tests."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import text

from app.config import clear_settings_cache
from app.db import get_engine, get_session_factory, init_db, reset_db_engine
from app.models import Job

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "").strip()


@pytest.fixture(scope="module")
def pg_env():
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set; skipping Postgres integration tests.")

    prev = {
        k: os.environ.get(k)
        for k in ("DATABASE_URL", "LLM_PROVIDER", "EMBEDDING_PROVIDER", "EMBEDDING_DIM")
    }
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_PROVIDER"] = "local"
    os.environ["EMBEDDING_DIM"] = str(Job.embedding.type.dim)
    clear_settings_cache()
    reset_db_engine()

    init_db()
    yield TEST_DATABASE_URL

    reset_db_engine()
    for k, val in prev.items():
        if val is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = val
    clear_settings_cache()


@pytest.fixture()
def pg_db(pg_env):
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("TRUNCATE TABLE user_tokens, feedback, resumes, user_memory, users, jobs RESTART IDENTITY CASCADE;")
        )
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
