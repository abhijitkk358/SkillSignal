"""Tests for P6: bearer token auth (/auth/guest) and removal of client-supplied user_id."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from agent.tools import TOOL_SCHEMAS, execute_tool
from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.limits import reset_limits
from app.main import app, hash_token
from app.models import Resume, UserMemory, UserToken
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


def _setup_auth_env(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_p6.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    init_db()


def test_all_user_endpoints_require_bearer_token_and_reject_spoofing(tmp_path: Path, monkeypatch):
    _setup_auth_env(tmp_path, monkeypatch)

    with TestClient(app) as client:
        assert client.post("/resume", data={"raw_text": "Python SQL"}).status_code == 401
        assert client.get("/match").status_code == 401
        assert client.get("/match/1").status_code == 404
        assert client.post("/feedback", json={"job_id": 1, "signal": 1}).status_code == 401
        assert client.post("/chat", json={"message": "python jobs"}).status_code == 401
        assert client.get("/me/export").status_code == 401
        assert client.delete("/me").status_code == 401

        # Spoofed X-User-Id or invalid bearer token must still fail with 401
        assert client.get("/me/export", headers={"X-User-Id": "1"}).status_code == 401
        assert client.get("/match", headers={"Authorization": "Bearer invalid-token"}).status_code == 401


def test_guest_token_hashed_and_users_isolated(tmp_path: Path, monkeypatch):
    _setup_auth_env(tmp_path, monkeypatch)

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="greenhouse:stripe",
                        external_id="p6-1",
                        title="Backend Python Engineer",
                        company="Stripe",
                        location="Remote",
                        remote=True,
                        description="Python, FastAPI, PostgreSQL, Docker.",
                        url="https://example.com/p6-1",
                    )
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        a1 = client.post("/auth/guest", json={"name": "Alice"})
        a2 = client.post("/auth/guest", json={"name": "Bob"})
        assert a1.status_code == 200 and a2.status_code == 200
        tok1 = a1.json()["access_token"]
        tok2 = a2.json()["access_token"]
        uid1 = a1.json()["user_id"]
        uid2 = a2.json()["user_id"]
        assert uid1 != uid2
        assert tok1 != tok2

        h1 = {"Authorization": f"Bearer {tok1}"}
        h2 = {"Authorization": f"Bearer {tok2}"}

        # Raw token must never be stored in DB; only its SHA-256 hash
        with SessionLocal() as db:
            stored = db.execute(select(UserToken).where(UserToken.user_id == uid1)).scalar_one()
            assert stored.token_hash == hash_token(tok1)
            assert stored.token_hash != tok1

        # User 1 uploads resume, User 2 still has no resume (404 on /match)
        r1 = client.post("/resume", headers=h1, data={"raw_text": "Python FastAPI SQL Docker"})
        assert r1.status_code == 200
        assert r1.json()["user_id"] == uid1

        assert client.get("/match", headers=h1).status_code == 200
        assert client.get("/match", headers=h2).status_code == 404

        # Deleted user's token is immediately rejected
        assert client.delete("/me", headers=h1).status_code == 200
        assert client.get("/match", headers=h1).status_code == 401
        assert client.get("/me/export", headers=h2).status_code == 200


def test_tool_execution_binds_default_user_id_and_ignores_spoofed_arg(tmp_path: Path, monkeypatch):
    _setup_auth_env(tmp_path, monkeypatch)

    for schema in TOOL_SCHEMAS:
        props = schema["function"]["parameters"].get("properties", {})
        assert "user_id" not in props

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        res = execute_tool(
            db,
            "save_preference",
            {"user_id": 999, "key": "remote_only", "value": True},
            default_user_id=1,
        )
        assert res["saved"] is True
        assert db.execute(select(UserMemory).where(UserMemory.user_id == 999)).scalar_one_or_none() is None
        mem_1 = db.execute(select(UserMemory).where(UserMemory.user_id == 1)).scalar_one_or_none()
        assert mem_1 is not None
        assert mem_1.preferences["remote_only"] is True
        assert db.execute(select(Resume).where(Resume.user_id == 999)).scalars().all() == []
