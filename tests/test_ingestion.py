"""Tests for job-board source adapters and ingestion pipeline."""

from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.models import Base, Job
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob, clean_html


class StubSource(JobSource):
    def __init__(self, jobs: list[RawJob], source_name: str = "stub", ok: bool = True):
        self._jobs = jobs
        self.source_name = source_name
        self._ok = ok

    def fetch(self) -> FetchResult:
        return FetchResult(jobs=list(self._jobs), ok=self._ok)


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

    stats1 = run_ingestion(
        db,
        sources=[
            StubSource([job_a], source_name="greenhouse:stripe"),
            StubSource([job_b], source_name="lever:plaid"),
        ],
        use_llm=False,
    )
    assert stats1.fetched == 2
    assert stats1.inserted == 2
    assert stats1.updated == 0
    assert stats1.deactivated == 0
    assert stats1.failed_sources == []

    # Re-run unchanged -> both skipped
    stats2 = run_ingestion(
        db,
        sources=[
            StubSource([job_a], source_name="greenhouse:stripe"),
            StubSource([job_b], source_name="lever:plaid"),
        ],
        use_llm=False,
    )
    assert stats2.skipped_unchanged == 2
    assert stats2.inserted == 0
    assert stats2.updated == 0

    # Update job_a, remove job_b from successful lever:plaid -> job_a updated, job_b marked inactive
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
    stats3 = run_ingestion(
        db,
        sources=[
            StubSource([job_a_updated], source_name="greenhouse:stripe"),
            StubSource([], source_name="lever:plaid"),
        ],
        use_llm=False,
    )
    assert stats3.updated == 1
    assert stats3.deactivated == 1

    rows = db.execute(select(Job).order_by(Job.external_id)).scalars().all()
    assert rows[0].is_active is True
    assert "kubernetes" in rows[0].skills
    assert rows[1].is_active is False
    db.close()


def test_failed_source_leaves_jobs_active():
    db = _make_db()
    job_a = RawJob(
        source="greenhouse:stripe",
        external_id="1",
        title="Backend Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Python and SQL.",
        url="https://example.com/jobs/1",
    )
    run_ingestion(db, sources=[StubSource([job_a], source_name="greenhouse:stripe")], use_llm=False)

    stats = run_ingestion(
        db,
        sources=[StubSource([], source_name="greenhouse:stripe", ok=False)],
        use_llm=False,
    )
    assert stats.deactivated == 0
    assert stats.failed_sources == ["greenhouse:stripe"]
    row = db.execute(select(Job).where(Job.external_id == "1")).scalar_one()
    assert row.is_active is True
    db.close()


def test_two_sources_one_fails_one_succeeds_with_removal():
    db = _make_db()
    job_stripe = RawJob(
        source="greenhouse:stripe",
        external_id="10",
        title="Backend Engineer",
        company="Stripe",
        location="Remote",
        remote=True,
        description="Python and SQL.",
        url="https://example.com/jobs/10",
    )
    job_plaid = RawJob(
        source="lever:plaid",
        external_id="20",
        title="Frontend Engineer",
        company="Plaid",
        location="Remote",
        remote=True,
        description="TypeScript and React.",
        url="https://example.com/jobs/20",
    )
    run_ingestion(
        db,
        sources=[
            StubSource([job_stripe], source_name="greenhouse:stripe"),
            StubSource([job_plaid], source_name="lever:plaid"),
        ],
        use_llm=False,
    )

    stats = run_ingestion(
        db,
        sources=[
            StubSource([], source_name="greenhouse:stripe", ok=False),
            StubSource([], source_name="lever:plaid", ok=True),
        ],
        use_llm=False,
    )
    assert stats.failed_sources == ["greenhouse:stripe"]
    assert stats.deactivated == 1

    stripe_row = db.execute(select(Job).where(Job.source == "greenhouse:stripe")).scalar_one()
    plaid_row = db.execute(select(Job).where(Job.source == "lever:plaid")).scalar_one()
    assert stripe_row.is_active is True
    assert plaid_row.is_active is False
    db.close()


def test_ingestion_long_location_and_url():
    db = _make_db()
    long_location = "; ".join(f"City {i}, State {i}" for i in range(40))
    assert len(long_location) > 255
    job = RawJob(
        source="greenhouse:databricks",
        external_id="999",
        title="Forward Deployed Engineer " + ("X" * 520),
        company="Databricks",
        location=long_location,
        remote=False,
        description="Python and SQL role.",
        url="https://example.com/" + ("a" * 1100),
    )
    stats = run_ingestion(db, sources=[StubSource([job])], use_llm=False)
    assert stats.inserted == 1
    stored = db.execute(select(Job).where(Job.external_id == "999")).scalar_one()
    assert stored.location == long_location
    db.close()


def test_ingestion_interleaves_sources_caps_max_jobs_and_stops_on_404(monkeypatch):
    from ingestion import run as ingest_run

    db = _make_db()
    stripe_jobs = [
        RawJob(
            source="greenhouse:stripe",
            external_id=f"s-{i}",
            title=f"Stripe Role {i}",
            company="Stripe",
            location="Remote",
            remote=True,
            description="Python SQL",
            url=f"https://example.com/s/{i}",
        )
        for i in range(4)
    ]
    paytm_jobs = [
        RawJob(
            source="lever:paytm",
            external_id=f"p-{i}",
            title=f"Paytm Role {i}",
            company="Paytm",
            location="Bengaluru",
            remote=False,
            description="Python FastAPI",
            url=f"https://example.com/p/{i}",
        )
        for i in range(4)
    ]

    class _NotFound(Exception):
        status_code = 404

    calls = {"n": 0}

    def fail_404(*args, **kwargs):
        calls["n"] += 1
        raise _NotFound("model not found")

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    from app.config import clear_settings_cache
    clear_settings_cache()
    monkeypatch.setattr(ingest_run, "parse_structured", fail_404)

    stats = run_ingestion(
        db,
        sources=[
            StubSource(stripe_jobs, source_name="greenhouse:stripe"),
            StubSource(paytm_jobs, source_name="lever:paytm"),
        ],
        use_llm=True,
        max_jobs=4,
    )
    assert stats.inserted == 4
    assert calls["n"] == 1
    sources_inserted = set(db.execute(select(Job.source)).scalars().all())
    assert sources_inserted == {"greenhouse:stripe", "lever:paytm"}
    db.close()
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    clear_settings_cache()
