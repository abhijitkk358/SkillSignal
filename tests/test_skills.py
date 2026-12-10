"""Tests for skill alias normalization and consistent salary_min preference key."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agent.tools import TOOL_SCHEMAS, tool_save_preference
from app.llm import extract_skills_from_text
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
