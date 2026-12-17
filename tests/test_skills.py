"""Tests for skill alias normalization and consistent salary_min preference key."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agent.tools import TOOL_SCHEMAS, tool_save_preference
from app.llm import (
    _infer_seniority,
    extract_skills_from_text,
    heuristic_parse_job,
    heuristic_parse_resume,
)
from app.models import Base
from app.schemas import JobParsed, ResumeParsed
from app.skills import ALIASES, normalize_skill
from matching.rank import compute_skill_overlap


def test_aliases_size_and_normalize_skill():
    assert len(ALIASES) >= 40
    assert normalize_skill("  Postgres ") == "postgresql"
    assert normalize_skill("NODE") == "node.js"
    assert normalize_skill("NodeJS") == "node.js"
    assert normalize_skill("Golang") == "go"
    assert normalize_skill("K8s") == "kubernetes"
    assert normalize_skill("JS") == "javascript"
    assert normalize_skill("TS") == "typescript"
    assert normalize_skill("ML") == "machine learning"
    assert normalize_skill("sklearn") == "scikit-learn"
    assert normalize_skill("GH Actions") == "github actions"
    assert normalize_skill("  FastAPI  ") == "fastapi"


def test_extract_skills_and_pydantic_validators_normalize_aliases():
    extracted = extract_skills_from_text("Built services with Postgres, k8s, golang, sklearn, and GH Actions.")
    assert "postgresql" in extracted
    assert "kubernetes" in extracted
    assert "go" in extracted
    assert "scikit-learn" in extracted
    assert "github actions" in extracted

    job = JobParsed(title="Backend", skills=["Postgres", "postgresql", "K8s", "JS"])
    assert job.skills == ["postgresql", "kubernetes", "javascript"]

    resume = ResumeParsed(skills=["NodeJS", "node", "TS", "sklearn"])
    assert resume.skills == ["node.js", "typescript", "scikit-learn"]


def test_compute_skill_overlap_matches_aliased_skills():
    ratio, matched, missing = compute_skill_overlap(
        resume_skills=["postgres", "k8s", "ts"],
        job_skills=["postgresql", "kubernetes", "typescript", "docker"],
    )
    assert ratio == 0.75
    assert matched == ["postgresql", "kubernetes", "typescript"]
    assert missing == ["docker"]


def test_salary_min_key_consistency():
    save_pref_schema = next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "save_preference")
    desc = save_pref_schema["function"]["description"]
    assert "salary_min" in desc
    assert "min_salary" not in desc

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    res = tool_save_preference(db, user_id=1, key="salary_min", value=120000)
    assert res["preferences"]["salary_min"] == 120000
    db.close()


def test_ambiguous_short_terms_not_extracted_and_tech_contexts_preserved():
    noisy = (
        "Account Executive leading go-to-market strategy and next steps. "
        "Please upload your CV; TS/SCI clearance or PG accommodation available; "
        "key node of the network. Enjoy the rest of your week!"
    )
    assert extract_skills_from_text(noisy) == []

    real_tech = extract_skills_from_text(
        "Built REST APIs in Go, Python, Next.js, Node.js, TypeScript, Computer Vision, and PostgreSQL."
    )
    for expected in ("rest", "go", "python", "next.js", "node.js", "typescript", "computer vision", "postgresql"):
        assert expected in real_tech


def test_seniority_remote_and_resume_role_heuristics():
    assert _infer_seniority("Internal Tools Engineer", "") == "mid"
    assert _infer_seniority("International Growth Specialist", "") == "mid"
    assert _infer_seniority("Software Engineer", "You will report to the engineering manager.") == "mid"
    assert _infer_seniority("Associate Director, Sales", "") == "lead"
    assert _infer_seniority("Associate Software Engineer", "") == "junior"
    assert _infer_seniority("Backend Engineering Intern", "") == "intern"

    assert heuristic_parse_job("Systems Engineer", "We use distributed systems in production.").remote is False
    assert heuristic_parse_job("Backend Engineer", "This role is not remote and requires office work.").remote is False
    assert heuristic_parse_job("Backend Engineer", "Fully remote work from home role.").remote is True

    fresher_resume = (
        "Computer Science graduate (2026) from Bengaluru seeking Backend / Python / Full-Stack "
        "fresher or intern roles. Built FastAPI REST APIs with PostgreSQL, SQL, Docker, Git, and "
        "Python; familiar with React and AWS."
    )
    parsed = heuristic_parse_resume(fresher_resume)
    assert "Frontend Engineer" not in parsed.roles[:1]
    assert "Backend Engineer" in parsed.roles or "Full Stack Engineer" in parsed.roles
    assert "Bengaluru" in parsed.preferred_locations


def test_sales_account_executive_does_not_outrank_backend_intern(tmp_path: Path, monkeypatch):
    from app.config import clear_settings_cache
    from app.db import get_session_factory, init_db, reset_db_engine
    from ingestion.run import run_ingestion
    from ingestion.sources import FetchResult, JobSource, RawJob
    from matching.rank import match_user_resume
    from app.models import Resume, User

    db_file = tmp_path / "repro_rest.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    clear_settings_cache()
    reset_db_engine()
    init_db()

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="stub",
                        external_id="ae-1",
                        title="Account Executive",
                        company="SalesCo",
                        location="Remote",
                        remote=True,
                        description="Drive B2B SaaS go-to-market sales and close deals. Enjoy the rest of your week!",
                        url="https://example.com/ae-1",
                    ),
                    RawJob(
                        source="stub",
                        external_id="be-1",
                        title="Backend Engineer Intern",
                        company="TechCo",
                        location="Bengaluru, India",
                        remote=False,
                        description="Build REST APIs using Python, FastAPI, PostgreSQL, SQL, and Docker.",
                        url="https://example.com/be-1",
                    ),
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)
        u = User(name="fresher")
        db.add(u)
        db.flush()
        db.add(
            Resume(
                user_id=u.id,
                raw_text="Python FastAPI PostgreSQL developer",
                parsed={"skills": ["python", "fastapi", "postgresql", "rest"], "years_experience": 0.5, "roles": ["Backend Engineer"], "preferred_locations": ["Bengaluru"]},
                embedding=[0.01] * 384,
            )
        )
        db.commit()
        ranked = match_user_resume(db, user_id=u.id, limit=10)
        assert ranked.matches[0].company == "TechCo"
        ae = next(m for m in ranked.matches if m.company == "SalesCo")
        assert ae.matched_skills == []
        assert ae.skill_overlap == 0.0
