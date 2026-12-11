"""Tests for P9: GET /me/export, DELETE /me cascades, log privacy, and isolation across users."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.limits import reset_limits
from app.main import app
from app.models import Feedback, Resume, User, UserMemory, UserToken
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


def test_export_and_delete_my_data_leaves_other_users_intact(tmp_path: Path, monkeypatch, caplog):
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

    secret_resume_1 = "SENSITIVE_RESUME_MARKER_ONE Python FastAPI SQL"
    secret_resume_2 = "SENSITIVE_RESUME_MARKER_TWO React TypeScript CSS"
    caplog.set_level(logging.INFO)

    with TestClient(app) as client:
        # Unauthenticated requests must fail with 401
        assert client.get("/me/export").status_code == 401
        assert client.delete("/me").status_code == 401

        a1 = client.post("/auth/guest", json={"name": "User One"})
        a2 = client.post("/auth/guest", json={"name": "User Two"})
        assert a1.status_code == 200 and a2.status_code == 200
        tok1 = a1.json()["access_token"]
        tok2 = a2.json()["access_token"]
        u1_id = a1.json()["user_id"]
        u2_id = a2.json()["user_id"]
        h1 = {"Authorization": f"Bearer {tok1}"}
        h2 = {"Authorization": f"Bearer {tok2}"}

        # Seed two users with resumes, feedback, and saved memory
        r1 = client.post("/resume", headers=h1, data={"raw_text": secret_resume_1})
        r2 = client.post("/resume", headers=h2, data={"raw_text": secret_resume_2})
        assert r1.status_code == 200 and r2.status_code == 200

        job_id = client.get("/match", headers=h1).json()["matches"][0]["job_id"]
        assert client.post("/feedback", headers=h1, json={"job_id": job_id, "signal": 1}).status_code == 200
        assert client.post("/feedback", headers=h2, json={"job_id": job_id, "signal": -1}).status_code == 200

        assert client.post("/chat", headers=h1, json={"message": "remote only"}).status_code == 200
        assert client.post("/chat", headers=h2, json={"message": "remote only"}).status_code == 200

        # Export User 1 data
        export_resp = client.get("/me/export", headers=h1)
        assert export_resp.status_code == 200
        exported = export_resp.json()
        assert exported["user"]["id"] == u1_id
        assert exported["user"]["name"] == "User One"
        assert len(exported["resumes"]) == 1
        assert exported["resumes"][0]["raw_text"] == secret_resume_1
        assert len(exported["feedback"]) == 1
        assert exported["feedback"][0]["signal"] == 1
        assert exported["memory"]["preferences"]["remote_only"] is True

        # Delete User 1
        del_resp = client.delete("/me", headers=h1)
        assert del_resp.status_code == 200
        assert del_resp.json() == {"status": "deleted", "user_id": u1_id}

        assert client.get("/me/export", headers=h1).status_code == 401
        assert client.delete("/me", headers=h1).status_code == 401

    all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_resume_1 not in all_logs
    assert secret_resume_2 not in all_logs
    assert tok1 not in all_logs
    assert tok2 not in all_logs

    with SessionLocal() as db:
        assert db.get(User, u1_id) is None
        assert db.execute(select(UserToken).where(UserToken.user_id == u1_id)).scalars().all() == []
        assert db.execute(select(Resume).where(Resume.user_id == u1_id)).scalars().all() == []
        assert db.execute(select(Feedback).where(Feedback.user_id == u1_id)).scalars().all() == []
        assert db.execute(select(UserMemory).where(UserMemory.user_id == u1_id)).scalars().all() == []

        # User 2 must remain intact
        assert db.get(User, u2_id) is not None
        assert len(db.execute(select(UserToken).where(UserToken.user_id == u2_id)).scalars().all()) == 1
        assert len(db.execute(select(Resume).where(Resume.user_id == u2_id)).scalars().all()) == 1
        assert len(db.execute(select(Feedback).where(Feedback.user_id == u2_id)).scalars().all()) == 1
        assert len(db.execute(select(UserMemory).where(UserMemory.user_id == u2_id)).scalars().all()) == 1
