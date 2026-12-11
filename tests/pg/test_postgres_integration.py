"""Integration tests running against real PostgreSQL + pgvector."""

from __future__ import annotations

from sqlalchemy import select, text

from app.embeddings import embed_text
from app.models import Feedback, Job, Resume, User, UserMemory, UserToken
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob
from matching.rank import match_user_resume
from matching.search import (
    SearchFilters,
    _postgres_fts_top_k,
    _postgres_vector_top_k,
    hybrid_search,
)


class _StubSource(JobSource):
    def __init__(self, jobs: list[RawJob], source_name: str, ok: bool = True):
        self._jobs = jobs
        self.source_name = source_name
        self._ok = ok

    def fetch(self) -> FetchResult:
        return FetchResult(jobs=list(self._jobs), ok=self._ok)


def _seed_sample_jobs(pg_db) -> None:
    stripe = RawJob(
        source="greenhouse:stripe",
        external_id="pg-1",
        title="Backend Python Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Build APIs in Python, FastAPI, PostgreSQL, SQL, Docker, and Kubernetes. $140,000 - $175,000.",
        url="https://example.com/pg-1",
    )
    figma = RawJob(
        source="greenhouse:figma",
        external_id="pg-2",
        title="Frontend React Engineer",
        company="Figma",
        location="San Francisco, CA",
        remote=False,
        description="Build browser design tools with TypeScript, React, Next.js, GraphQL, and CSS. $150,000 - $185,000.",
        url="https://example.com/pg-2",
    )
    cloudflare = RawJob(
        source="greenhouse:cloudflare",
        external_id="pg-3",
        title="Remote Python Platform Engineer",
        company="Cloudflare",
        location="Remote",
        remote=True,
        description="Work on Python, FastAPI, PostgreSQL, and Docker services. $115,000 - $125,000.",
        url="https://example.com/pg-3",
    )
    run_ingestion(
        pg_db,
        sources=[
            _StubSource([stripe], source_name="greenhouse:stripe"),
            _StubSource([figma], source_name="greenhouse:figma"),
            _StubSource([cloudflare], source_name="greenhouse:cloudflare"),
        ],
        use_llm=False,
    )


def test_pg_init_db_creates_extension_tables_and_indexes(pg_db):
    ext = pg_db.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector';")).scalar()
    assert ext == "vector"

    tables = set(
        pg_db.execute(
            text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
        ).scalars()
    )
    assert {"jobs", "users", "user_tokens", "resumes", "feedback", "user_memory"}.issubset(tables)

    indexes = {
        row[0]: row[1]
        for row in pg_db.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'jobs';")
        ).all()
    }
    assert "ix_jobs_embedding_hnsw" in indexes
    assert "USING hnsw" in indexes["ix_jobs_embedding_hnsw"]
    assert "ix_jobs_tsv_gin" in indexes
    assert "USING gin" in indexes["ix_jobs_tsv_gin"]
    assert "uq_jobs_source_external_id" in indexes


def test_pg_ingestion_insert_update_deactivate(pg_db):
    j1 = RawJob(
        source="greenhouse:stripe",
        external_id="100",
        title="Backend Python Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Python, FastAPI, PostgreSQL, Docker.",
        url="https://example.com/100",
    )
    j2 = RawJob(
        source="lever:spotify",
        external_id="200",
        title="Data Engineer",
        company="Spotify",
        location="New York, NY",
        remote=False,
        description="SQL, Airflow, Spark.",
        url="https://example.com/200",
    )
    s1 = run_ingestion(
        pg_db,
        sources=[
            _StubSource([j1], source_name="greenhouse:stripe"),
            _StubSource([j2], source_name="lever:spotify"),
        ],
        use_llm=False,
    )
    assert s1.inserted == 2
    assert s1.deactivated == 0

    j1_updated = RawJob(
        source="greenhouse:stripe",
        external_id="100",
        title="Senior Backend Python Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Python, FastAPI, PostgreSQL, Docker, Kubernetes.",
        url="https://example.com/100",
    )
    s2 = run_ingestion(
        pg_db,
        sources=[
            _StubSource([j1_updated], source_name="greenhouse:stripe"),
            _StubSource([], source_name="lever:spotify"),
        ],
        use_llm=False,
    )
    assert s2.updated == 1
    assert s2.deactivated == 1

    rows = pg_db.execute(select(Job).order_by(Job.external_id)).scalars().all()
    assert rows[0].is_active is True
    assert "kubernetes" in rows[0].skills
    assert rows[1].is_active is False


def test_pg_vector_search_ordering(pg_db):
    _seed_sample_jobs(pg_db)
    q_vec = embed_text("Backend Python Engineer FastAPI PostgreSQL Docker Kubernetes")
    ids = _postgres_vector_top_k(pg_db, q_vec, filters=None, limit=10)
    assert len(ids) == 3
    top_job = pg_db.get(Job, ids[0])
    assert top_job is not None
    assert top_job.company in {"Stripe", "Cloudflare"}


def test_pg_fts_or_query(pg_db):
    _seed_sample_jobs(pg_db)
    fifteen_skills = (
        "python fastapi postgresql docker kubernetes terraform react typescript "
        "next.js pytorch rag airflow dbt snowflake redis"
    )
    ids = _postgres_fts_top_k(pg_db, fifteen_skills, filters=None, limit=10)
    companies = {pg_db.get(Job, jid).company for jid in ids}
    assert companies == {"Stripe", "Figma", "Cloudflare"}
    assert pg_db.get(Job, ids[0]).company == "Stripe"
    assert _postgres_fts_top_k(pg_db, "   ", filters=None, limit=10) == []


def test_pg_hybrid_rrf_merge(pg_db):
    _seed_sample_jobs(pg_db)
    results = hybrid_search(
        pg_db,
        query="Python FastAPI PostgreSQL Docker Kubernetes",
        top_k=10,
        candidate_pool=50,
        mode="hybrid",
    )
    assert len(results) == 3
    assert results[0].job.company == "Stripe"
    assert results[0].vector_rank is not None
    assert results[0].fts_rank is not None
    scores = [r.search_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_pg_match_user_resume_with_filters(pg_db):
    _seed_sample_jobs(pg_db)
    user = User(name="pg-tester")
    pg_db.add(user)
    pg_db.flush()

    resume_text = "Backend Engineer skilled in Python, FastAPI, PostgreSQL, SQL, Docker."
    resume = Resume(
        user_id=user.id,
        raw_text=resume_text,
        parsed={
            "skills": ["python", "fastapi", "postgresql", "sql", "docker"],
            "years_experience": 2.0,
            "roles": ["Backend Engineer"],
            "preferred_locations": ["Remote"],
        },
        embedding=embed_text(resume_text),
    )
    pg_db.add(resume)
    pg_db.commit()

    ranked = match_user_resume(
        pg_db,
        user_id=user.id,
        filters=SearchFilters(remote=True, salary_min=130000),
        limit=10,
    )
    assert len(ranked.matches) == 1
    match = ranked.matches[0]
    assert match.company == "Stripe"
    assert match.remote is True
    assert match.salary_max >= 130000
    assert match.one_skill_away == "kubernetes"


def test_pg_delete_user_cascades(pg_db):
    _seed_sample_jobs(pg_db)
    job = pg_db.execute(select(Job).limit(1)).scalar_one()

    u1 = User(name="pg-delete-1")
    u2 = User(name="pg-keep-2")
    pg_db.add_all([u1, u2])
    pg_db.flush()

    for u in (u1, u2):
        pg_db.add(UserToken(user_id=u.id, token_hash=f"hash-{u.id}"))
        pg_db.add(
            Resume(
                user_id=u.id,
                raw_text="Python SQL",
                parsed={"skills": ["python", "sql"], "years_experience": 1.0, "roles": ["Backend"], "preferred_locations": ["Remote"]},
                embedding=embed_text("Python SQL"),
            )
        )
        pg_db.add(Feedback(user_id=u.id, job_id=job.id, signal=1))
        pg_db.add(UserMemory(user_id=u.id, preferences={"remote_only": True}, summary="remote_only: True"))
    pg_db.commit()

    u1_id, u2_id = u1.id, u2.id
    pg_db.delete(u1)
    pg_db.commit()

    assert pg_db.get(User, u1_id) is None
    assert pg_db.execute(select(UserToken).where(UserToken.user_id == u1_id)).scalars().all() == []
    assert pg_db.execute(select(Resume).where(Resume.user_id == u1_id)).scalars().all() == []
    assert pg_db.execute(select(Feedback).where(Feedback.user_id == u1_id)).scalars().all() == []
    assert pg_db.execute(select(UserMemory).where(UserMemory.user_id == u1_id)).scalars().all() == []

    assert pg_db.get(User, u2_id) is not None
    assert len(pg_db.execute(select(UserToken).where(UserToken.user_id == u2_id)).scalars().all()) == 1
    assert len(pg_db.execute(select(Resume).where(Resume.user_id == u2_id)).scalars().all()) == 1
    assert len(pg_db.execute(select(Feedback).where(Feedback.user_id == u2_id)).scalars().all()) == 1
    assert len(pg_db.execute(select(UserMemory).where(UserMemory.user_id == u2_id)).scalars().all()) == 1
