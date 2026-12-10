"""Tests for P9: GET /me/export, DELETE /me cascades, and isolation across users."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.limits import reset_limits
from app.main import app
from app.models import Feedback, Resume, User, UserMemory
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


def test_export_and_delete_my_data_leaves_other_users_intact(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_p9.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    init_db()

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="greenhouse:stripe",
                        external_id="p9-1",
                        title="Python Backend Engineer",
                        company="Stripe",
                        location="Remote",
                        remote=True,
                        description="Python, FastAPI, PostgreSQL, Docker.",
                        url="https://example.com/p9-1",
                    )
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        # Unauthenticated requests must fail with 401
        assert client.get("/me/export").status_code == 401
        assert client.delete("/me").status_code == 401

        # Seed two users with resumes, feedback, and saved memory
        r1 = client.post("/resume", data={"user_id": "101", "name": "User One", "raw_text": "Python FastAPI SQL"})
        r2 = client.post("/resume", data={"user_id": "102", "name": "User Two", "raw_text": "React TypeScript CSS"})
        assert r1.status_code == 200 and r2.status_code == 200

        job_id = client.get("/match/101").json()["matches"][0]["job_id"]
        assert client.post("/feedback", json={"user_id": 101, "job_id": job_id, "signal": 1}).status_code == 200
        assert client.post("/feedback", json={"user_id": 102, "job_id": job_id, "signal": -1}).status_code == 200

        assert client.post("/chat", json={"user_id": 101, "message": "remote only"}).status_code == 200
        assert client.post("/chat", json={"user_id": 102, "message": "remote only"}).status_code == 200

        # Export User 101 data
        export_resp = client.get("/me/export", headers={"X-User-Id": "101"})
        assert export_resp.status_code == 200
        exported = export_resp.json()
        assert exported["user"]["id"] == 101
        assert exported["user"]["name"] == "User One"
        assert len(exported["resumes"]) == 1
        assert exported["resumes"][0]["raw_text"] == "Python FastAPI SQL"
        assert len(exported["feedback"]) == 1
        assert exported["feedback"][0]["signal"] == 1
        assert exported["memory"]["preferences"]["remote_only"] is True

        # Delete User 101
        del_resp = client.delete("/me", headers={"X-User-Id": "101"})
        assert del_resp.status_code == 200
        assert del_resp.json() == {"status": "deleted", "user_id": 101}

        assert client.get("/me/export", headers={"X-User-Id": "101"}).status_code == 404
        assert client.delete("/me", headers={"X-User-Id": "101"}).status_code == 404

    with SessionLocal() as db:
        assert db.get(User, 101) is None
        assert db.execute(select(Resume).where(Resume.user_id == 101)).scalars().all() == []
        assert db.execute(select(Feedback).where(Feedback.user_id == 101)).scalars().all() == []
        assert db.execute(select(UserMemory).where(UserMemory.user_id == 101)).scalars().all() == []

        # User 102 must remain intact
        assert db.get(User, 102) is not None
        assert len(db.execute(select(Resume).where(Resume.user_id == 102)).scalars().all()) == 1
        assert len(db.execute(select(Feedback).where(Feedback.user_id == 102)).scalars().all()) == 1
        assert len(db.execute(select(UserMemory).where(UserMemory.user_id == 102)).scalars().all()) == 1
