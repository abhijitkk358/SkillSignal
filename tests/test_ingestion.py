"""Tests for job-board source adapters and ingestion pipeline."""

from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.models import Base, Job
from ingestion.run import run_ingestion
from ingestion.sources import JobSource, RawJob, clean_html


class StubSource(JobSource):
    def __init__(self, jobs: list[RawJob]):
        self._jobs = jobs

    def fetch(self) -> list[RawJob]:
        return list(self._jobs)


def _make_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)()


def test_clean_html():
    raw = "<div><p>Build <strong>Python</strong> &amp; FastAPI APIs.</p></div>"
    assert clean_html(raw) == "Build Python & FastAPI APIs."


def test_ingestion_upsert_skip_and_deactivate():
    db = _make_db()
    job_a = RawJob(
        source="greenhouse:stripe",
        external_id="1",
        title="Backend Python Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Use Python, FastAPI, PostgreSQL, and Docker to build APIs. $140,000 - $170,000",
        url="https://example.com/jobs/1",
    )
    job_b = RawJob(
        source="lever:plaid",
        external_id="2",
        title="Frontend Engineer",
        company="Plaid",
        location="New York, NY",
        remote=False,
        description="Use React and TypeScript to build banking UIs.",
        url="https://example.com/jobs/2",
    )

    stats1 = run_ingestion(db, sources=[StubSource([job_a, job_b])], use_llm=False)
    assert stats1.fetched == 2
    assert stats1.inserted == 2
    assert stats1.updated == 0
    assert stats1.deactivated == 0

    # Re-run unchanged -> both skipped
    stats2 = run_ingestion(db, sources=[StubSource([job_a, job_b])], use_llm=False)
    assert stats2.skipped_unchanged == 2
    assert stats2.inserted == 0
    assert stats2.updated == 0

    # Update job_a, drop job_b -> job_a updated, job_b marked inactive
    job_a_updated = RawJob(
        source="greenhouse:stripe",
        external_id="1",
        title="Senior Backend Python Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Use Python, FastAPI, PostgreSQL, Kubernetes, and Docker.",
        url="https://example.com/jobs/1",
    )
    stats3 = run_ingestion(db, sources=[StubSource([job_a_updated])], use_llm=False)
    assert stats3.updated == 1
    assert stats3.deactivated == 1

    rows = db.execute(select(Job).order_by(Job.external_id)).scalars().all()
    assert rows[0].is_active is True
    assert "kubernetes" in rows[0].skills
    assert rows[1].is_active is False
    db.close()
