"""Tests for structured output retries, hybrid search, ranking, feedback, and FastAPI routes."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from app import llm as llm_module
from app.config import clear_settings_cache
from app.db import reset_db_engine
from app.main import app
from app.schemas import JobParsed


def _setup_test_env(tmp_path: Path):
    db_file = tmp_path / "test_api.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_PROVIDER"] = "local"
    os.environ["EMBEDDING_DIM"] = "384"
    clear_settings_cache()
    reset_db_engine()


def test_structured_output_retries_twice(monkeypatch):
    os.environ["LLM_PROVIDER"] = "openai"
    os.environ["LLM_API_KEY"] = "test-key"
    clear_settings_cache()

    attempts = {"count": 0}

    def fake_openai(prompt, system_prompt, schema, api_key, model):
        attempts["count"] += 1
        if attempts["count"] < 3:
            return "{not valid json"
        return '{"title": "Backend Engineer", "skills": ["Python", "SQL"], "seniority": "mid", "remote": true}'

    monkeypatch.setattr(llm_module, "_call_openai_json", fake_openai)
    parsed = llm_module.parse_structured("Backend Engineer with Python and SQL", JobParsed, max_retries=2)
    assert attempts["count"] == 3
    assert parsed.title == "Backend Engineer"
    assert parsed.skills == ["python", "sql"]

    os.environ["LLM_PROVIDER"] = "mock"
    os.environ.pop("LLM_API_KEY", None)
    clear_settings_cache()


def test_api_resume_match_one_skill_away_and_feedback(tmp_path: Path):
    _setup_test_env(tmp_path)

    from app.db import get_session_factory, init_db
    from ingestion.run import run_ingestion
    from ingestion.sources import FetchResult, JobSource, RawJob

    init_db()
    SessionLocal = get_session_factory()

    sample_jobs = [
        RawJob(
            source="greenhouse:stripe",
            external_id="101",
            title="Python Backend Engineer",
            company="Stripe",
            location="Remote",
            remote=True,
            description="Python, FastAPI, PostgreSQL, Docker required. $130,000 - $160,000.",
            url="https://example.com/101",
        ),
        RawJob(
            source="greenhouse:cloudflare",
            external_id="102",
            title="Cloud Backend Engineer",
            company="Cloudflare",
            location="Remote",
            remote=True,
            description="Python, FastAPI, PostgreSQL, Docker, Kubernetes required. $150,000 - $180,000.",
            url="https://example.com/102",
        ),
        RawJob(
            source="lever:netflix",
            external_id="103",
            title="Frontend React Engineer",
            company="Netflix",
            location="Los Gatos, CA",
            remote=False,
            description="TypeScript, React, Next.js, CSS required.",
            url="https://example.com/103",
        ),
        RawJob(
            source="greenhouse:brex",
            external_id="104",
            title="Platform Python Engineer",
            company="Brex",
            location="Remote",
            remote=True,
            description="Python, FastAPI, PostgreSQL, Docker, AWS required.",
            url="https://example.com/104",
        ),
    ]

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(jobs=sample_jobs, ok=True)

    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        auth = client.post("/auth/guest", json={"name": "Alice"})
        assert auth.status_code == 200
        headers = {"Authorization": f"Bearer {auth.json()['access_token']}"}
        uid = auth.json()["user_id"]

        res = client.post(
            "/resume",
            headers=headers,
            data={
                "raw_text": "Backend Engineer with 2 years experience in Python, FastAPI, PostgreSQL, Docker.",
            },
        )
        assert res.status_code == 200
        assert res.json()["user_id"] == uid
        assert "python" in res.json()["parsed"]["skills"]

        match_before = client.get("/match", headers=headers, params={"remote": "true"}).json()
        matches_before = match_before["matches"]
        assert len(matches_before) == 3
        assert all(m["remote"] is True for m in matches_before)
        osa_skills = {m["one_skill_away"] for m in match_before["one_skill_away_jobs"]}
        assert {"kubernetes", "aws"}.issubset(osa_skills)

        cf_job = next(m for m in matches_before if m["company"] == "Cloudflare")
        brex_job = next(m for m in matches_before if m["company"] == "Brex")
        stripe_job = next(m for m in matches_before if m["company"] == "Stripe")

        assert client.post("/feedback", headers=headers, json={"job_id": cf_job["job_id"], "signal": 1}).status_code == 200
        assert client.post("/feedback", headers=headers, json={"job_id": brex_job["job_id"], "signal": 1}).status_code == 200
        assert client.post("/feedback", headers=headers, json={"job_id": stripe_job["job_id"], "signal": -1}).status_code == 200

        match_after = client.get("/match", headers=headers, params={"remote": "true"}).json()
        after_by_id = {m["job_id"]: m for m in match_after["matches"]}
        assert after_by_id[cf_job["job_id"]]["feedback_boost"] > after_by_id[stripe_job["job_id"]]["feedback_boost"]


def test_india_filter_excludes_indiana_substring(tmp_path: Path):
    _setup_test_env(tmp_path)

    from app.db import get_session_factory, init_db
    from ingestion.run import run_ingestion
    from ingestion.sources import FetchResult, JobSource, RawJob
    from matching.search import SearchFilters, hybrid_search

    init_db()

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="stub",
                        external_id="in-ok",
                        title="Python Backend Engineer",
                        company="Paytm",
                        location="Bengaluru, India",
                        remote=False,
                        description="Python FastAPI SQL",
                        url="https://example.com/in-ok",
                    ),
                    RawJob(
                        source="stub",
                        external_id="us-indiana",
                        title="Python Backend Engineer",
                        company="HoosierTech",
                        location="Indiana, United States",
                        remote=False,
                        description="Python FastAPI SQL",
                        url="https://example.com/us-indiana",
                    ),
                    RawJob(
                        source="stub",
                        external_id="us-indy",
                        title="Python Backend Engineer",
                        company="IndySoft",
                        location="Indianapolis, IN",
                        remote=False,
                        description="Python FastAPI SQL",
                        url="https://example.com/us-indy",
                    ),
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)
        res = hybrid_search(db, query="Python FastAPI SQL", filters=SearchFilters(india_or_remote=True, remote=False))
        companies = {r.job.company for r in res}
        assert companies == {"Paytm"}


def test_postgres_embedding_cosine_distance_compilation():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from app.models import Job

    stmt = select(Job.id).order_by(Job.embedding.cosine_distance([0.0] * 1536)).limit(5)
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in sql


def test_build_or_tsquery():
    from matching.search import _build_or_tsquery

    assert _build_or_tsquery("") == ""
    assert _build_or_tsquery("   ") == ""
    assert _build_or_tsquery("!@# $%^ &*() ++ ..") == ""

    # Deduplicates case-insensitively and preserves order
    assert _build_or_tsquery("Python python SQL sql FastAPI python") == "python | sql | fastapi"

    # Drops unsafe tsquery operators while preserving valid tokens like next.js
    assert _build_or_tsquery("python! & (fastapi):* 'next.js' | sql; -- ++ ..") == "python | fastapi | next.js | sql"

    # Caps at 30 terms
    forty_terms = " ".join(f"skill{i}" for i in range(40))
    built = _build_or_tsquery(forty_terms)
    parts = built.split(" | ")
    assert len(parts) == 30
    assert parts[0] == "skill0"
    assert parts[-1] == "skill29"


def test_ingest_endpoint_exposes_failed_sources(tmp_path: Path, monkeypatch):
    _setup_test_env(tmp_path)
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-secret")
    clear_settings_cache()

    from app.db import init_db
    from ingestion import run as ingest_run
    from ingestion.sources import FetchResult, JobSource

    init_db()

    class _FailingSource(JobSource):
        source_name = "greenhouse:broken"

        def fetch(self):
            return FetchResult(jobs=[], ok=False)

    monkeypatch.setattr(ingest_run, "build_default_sources", lambda: [_FailingSource()])

    with TestClient(app) as client:
        resp = client.post(
            "/ingest",
            headers={"X-Admin-Key": "test-admin-secret"},
            json={"max_llm_parse": 0, "use_llm": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["failed_sources"] == ["greenhouse:broken"]
        assert body["deactivated"] == 0
