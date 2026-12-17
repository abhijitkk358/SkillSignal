"""Tests for P12: India/fresher filters, extra source config, top skills to learn, and /stats."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.limits import reset_limits
from app.main import app
from app.schemas import JobMatchItem
from ingestion.run import run_ingestion
from ingestion.sources import (
    AdzunaSource,
    AshbySource,
    FetchResult,
    GreenhouseSource,
    JobSource,
    LeverSource,
    RawJob,
    SmartRecruitersSource,
    build_default_sources,
)
from matching.rank import top_skills_to_learn


def _setup_p12_env(tmp_path: Path, monkeypatch, **extra: str):
    db_file = tmp_path / "test_p12.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    for k, v in extra.items():
        monkeypatch.setenv(k, v)
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    init_db()


def test_india_or_remote_and_seniority_filters_and_top_skills(tmp_path: Path, monkeypatch):
    _setup_p12_env(tmp_path, monkeypatch)

    jobs = [
        RawJob(
            source="lever:paytm",
            external_id="in-1",
            title="Junior Backend Python Engineer",
            company="Paytm",
            location="Bengaluru, India",
            remote=False,
            description="Python, FastAPI, PostgreSQL, Kubernetes, Redis required.",
            url="https://example.com/in-1",
        ),
        RawJob(
            source="lever:meesho",
            external_id="in-2",
            title="Backend Engineering Intern",
            company="Meesho",
            location="Hyderabad",
            remote=False,
            description="Python, FastAPI, SQL, Kubernetes, AWS required.",
            url="https://example.com/in-2",
        ),
        RawJob(
            source="greenhouse:gitlab",
            external_id="in-3",
            title="Mid Backend Engineer",
            company="Gitlab",
            location="Anywhere",
            remote=True,
            description="Python, FastAPI, PostgreSQL, Terraform required.",
            url="https://example.com/in-3",
        ),
        RawJob(
            source="greenhouse:stripe",
            external_id="us-4",
            title="Senior Backend Engineer",
            company="Stripe",
            location="San Francisco, CA",
            remote=False,
            description="Python, FastAPI, PostgreSQL, Docker required.",
            url="https://example.com/us-4",
        ),
        RawJob(
            source="greenhouse:brex",
            external_id="rem-5",
            title="Senior Platform Engineer",
            company="Brex",
            location="Remote",
            remote=True,
            description="Python, FastAPI, PostgreSQL, Docker required.",
            url="https://example.com/rem-5",
        ),
    ]

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(jobs=jobs, ok=True)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        assert (
            client.post(
                "/resume",
                headers=h,
                data={"raw_text": "Fresher Python, FastAPI, PostgreSQL, SQL developer."},
            ).status_code
            == 200
        )

        # Default UI preset: intern/junior/mid + India or Remote
        res = client.get(
            "/match",
            headers=h,
            params={"seniorities": "intern,junior,mid", "india_or_remote": "true"},
        )
        assert res.status_code == 200
        body = res.json()
        companies = {m["company"] for m in body["matches"]}
        assert companies == {"Paytm", "Meesho", "Gitlab"}
        top_skills = [entry["skill"] for entry in body["top_skills_to_learn"]]
        assert top_skills[0] == "kubernetes"
        assert len(top_skills) <= 3

        # Include senior roles -> adds Remote Senior (Brex) while still excluding SF onsite (Stripe)
        res_all = client.get("/match", headers=h, params={"india_or_remote": "true"})
        assert res_all.status_code == 200
        companies_all = {m["company"] for m in res_all.json()["matches"]}
        assert companies_all == {"Paytm", "Meesho", "Gitlab", "Brex"}


def test_top_skills_to_learn_helper():
    dummy = [
        JobMatchItem(
            job_id=i,
            source="s",
            title="t",
            company="c",
            location="Remote",
            remote=True,
            seniority="junior",
            skills=[],
            salary_min=None,
            salary_max=None,
            url="https://example.com",
            search_score=0.5,
            skill_overlap=0.5,
            feedback_boost=0.0,
            final_score=0.5,
            matched_skills=[],
            missing_skills=missing,
        )
        for i, missing in enumerate(
            [
                ["kubernetes", "aws"],
                ["kubernetes", "terraform"],
                ["aws", "redis"],
                ["kubernetes"],
            ],
            start=1,
        )
    ]
    top = top_skills_to_learn(dummy, top_n=3)
    assert top[0] == {"skill": "kubernetes", "count": 3}
    assert top[1] == {"skill": "aws", "count": 2}
    assert len(top) == 3


def test_extra_sources_config_and_dead_slug_logging(tmp_path: Path, monkeypatch, caplog):
    _setup_p12_env(
        tmp_path,
        monkeypatch,
        EXTRA_GREENHOUSE_COMPANIES="customgh,stripe",
        EXTRA_LEVER_COMPANIES="customlv",
    )
    sources = build_default_sources()
    names = [s.source_name for s in sources]
    assert "greenhouse:customgh" in names
    assert "lever:customlv" in names
    assert names.count("greenhouse:stripe") == 1

    class _EmptyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if "lever.co" in url:
                return SimpleNamespace(status_code=200, json=lambda: [])
            return SimpleNamespace(status_code=200, json=lambda: {"jobs": []})

    monkeypatch.setattr(httpx, "Client", _EmptyClient)
    caplog.set_level(logging.WARNING)
    res_gh = GreenhouseSource("deadco").fetch()
    res_lv = LeverSource("deadlv").fetch()
    assert res_gh.ok is True and res_gh.jobs == []
    assert res_lv.ok is True and res_lv.jobs == []
    assert any("Greenhouse deadco returned 0 jobs; skipping" in rec.message for rec in caplog.records)
    assert any("Lever deadlv returned 0 jobs; skipping" in rec.message for rec in caplog.records)


def test_stats_endpoint_admin_protected(tmp_path: Path, monkeypatch):
    _setup_p12_env(tmp_path, monkeypatch)

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="stub",
                        external_id="s1",
                        title="Python Backend",
                        company="Paytm",
                        location="Bengaluru",
                        remote=False,
                        description="Python FastAPI SQL",
                        url="https://example.com/s1",
                    )
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        assert client.get("/stats").status_code == 403

        monkeypatch.setenv("ADMIN_API_KEY", "stats-secret")
        clear_settings_cache()

        assert client.post("/stats", headers={"X-Admin-Key": "stats-secret"}).status_code == 405
        assert client.get("/stats", headers={"X-Admin-Key": "wrong"}).status_code == 403

        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        assert client.post("/resume", headers=h, data={"raw_text": "Python SQL"}).status_code == 200
        assert client.post("/chat", headers=h, json={"message": "python jobs"}).status_code == 200
        assert client.post("/chat", headers=h, json={"message": "remote only"}).status_code == 200

        ok = client.get("/stats", headers={"X-Admin-Key": "stats-secret"})
        assert ok.status_code == 200
        assert ok.json() == {
            "users": 1,
            "resumes": 1,
            "chats": 2,
            "active_jobs": 1,
            "india_jobs": 1,
            "fresher_jobs": 0,
        }


def test_ashby_smartrecruiters_and_adzuna_sources(tmp_path: Path, monkeypatch):
    _setup_p12_env(
        tmp_path,
        monkeypatch,
        EXTRA_ASHBY_COMPANIES="customashby",
        EXTRA_SMARTRECRUITERS_COMPANIES="customsr",
        ADZUNA_APP_ID="app123",
        ADZUNA_APP_KEY="key456",
        ADZUNA_COUNTRY="in",
    )
    sources = build_default_sources()
    names = [s.source_name for s in sources]
    assert "greenhouse:groww" in names
    assert "ashby:sarvam" in names
    assert "ashby:customashby" in names
    assert "smartrecruiters:swiggy" in names
    assert "smartrecruiters:customsr" in names
    assert "adzuna:in" in names

    class _MockATSClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            if "ashbyhq.com" in url:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "jobs": [
                            {
                                "id": "a1",
                                "title": "AI Backend Engineer",
                                "location": "Bengaluru",
                                "isRemote": False,
                                "isListed": True,
                                "descriptionPlain": "Python, FastAPI, Postgres.",
                                "jobUrl": "https://jobs.ashbyhq.com/sarvam/a1",
                            },
                            {
                                "id": "a2",
                                "title": "Hidden Role",
                                "isListed": False,
                                "descriptionPlain": "Should be skipped",
                            },
                        ]
                    },
                )
            if "smartrecruiters.com" in url and url.endswith("/postings?limit=12"):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "content": [
                            {
                                "id": "sr1",
                                "name": "SDE I Backend",
                                "company": {"name": "SWIGGY"},
                                "location": {"fullLocation": "Bengaluru, KA, India", "remote": False},
                            }
                        ]
                    },
                )
            if "smartrecruiters.com" in url and "/postings/sr1" in url:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "postingUrl": "https://jobs.smartrecruiters.com/SWIGGY/sr1",
                        "jobAd": {
                            "sections": {
                                "jobDescription": {"text": "<p>Build scalable Java &amp; Python microservices.</p>"},
                                "qualifications": {"text": "<p>SQL and Docker required.</p>"},
                            }
                        },
                    },
                )
            if "adzuna.com" in url:
                assert params["app_id"] == "app123"
                assert params["app_key"] == "key456"
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "results": [
                            {
                                "id": "ad1",
                                "title": "Junior Python Engineer",
                                "company": {"display_name": "Acme India"},
                                "location": {"display_name": "Pune, Maharashtra"},
                                "description": "<p>Python FastAPI SQL</p>",
                                "redirect_url": "https://www.adzuna.in/details/ad1",
                                "salary_min": 900000,
                                "salary_max": 1200000,
                            }
                        ]
                    },
                )
            return SimpleNamespace(status_code=404, json=lambda: {})

    monkeypatch.setattr(httpx, "Client", _MockATSClient)

    ashby_res = AshbySource("sarvam").fetch()
    assert ashby_res.ok is True and len(ashby_res.jobs) == 1
    assert ashby_res.jobs[0].company == "Sarvam"
    assert ashby_res.jobs[0].location == "Bengaluru"

    sr_res = SmartRecruitersSource("swiggy").fetch()
    assert sr_res.ok is True and len(sr_res.jobs) == 1
    assert sr_res.jobs[0].company == "Swiggy"
    assert "Java & Python microservices" in sr_res.jobs[0].description

    az_res = AdzunaSource(app_id="app123", app_key="key456", country="in").fetch()
    assert az_res.ok is True and len(az_res.jobs) == 1
    assert az_res.jobs[0].salary_min == 900000
    assert az_res.jobs[0].location == "Pune, Maharashtra"

    # Without Adzuna credentials, AdzunaSource is not included
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    clear_settings_cache()
    assert all(not s.source_name.startswith("adzuna:") for s in build_default_sources())
