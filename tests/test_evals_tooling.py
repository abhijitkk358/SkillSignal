"""Tests for P10: evals/build_pool.py, evals/label_tool.py, graded metrics, and evals/run_evals.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import clear_settings_cache
from app.models import Base, Job
from evals.build_pool import build_pool
from evals.label_tool import run_labeling
from evals.run_evals import (
    _parse_filters,
    bootstrap_ci,
    evaluate_from_judgments,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


class _FixtureSource(JobSource):
    source_name = "fixture"

    def __init__(self, jobs: list[RawJob]):
        self._jobs = jobs

    def fetch(self) -> FetchResult:
        return FetchResult(jobs=list(self._jobs), ok=True)


def _seed_fixture_db():
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_PROVIDER"] = "local"
    os.environ["EMBEDDING_DIM"] = "384"
    clear_settings_cache()

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()

    jobs = [
        RawJob(
            source="fixture",
            external_id="f1",
            title="Python FastAPI Backend Engineer",
            company="Stripe",
            location="Remote",
            remote=True,
            description="Build APIs in Python, FastAPI, PostgreSQL, Docker.",
            url="https://example.com/f1",
        ),
        RawJob(
            source="fixture",
            external_id="f2",
            title="Data Intern SQL Airflow",
            company="Databricks",
            location="Remote",
            remote=True,
            description="ETL pipelines in Python, SQL, Airflow, dbt.",
            url="https://example.com/f2",
        ),
        RawJob(
            source="fixture",
            external_id="f3",
            title="Frontend React TypeScript Engineer",
            company="Figma",
            location="Remote",
            remote=True,
            description="Web UI with TypeScript, React, Next.js, CSS.",
            url="https://example.com/f3",
        ),
        RawJob(
            source="fixture",
            external_id="f4",
            title="On-site C++ Firmware Engineer",
            company="Zoox",
            location="Foster City, CA",
            remote=False,
            description="Embedded C++ and Linux firmware.",
            url="https://example.com/f4",
        ),
    ]
    run_ingestion(db, sources=[_FixtureSource(jobs)], use_llm=False)
    return db


def test_graded_metrics_and_bootstrap_ci():
    grades = {1: 2, 2: 1, 3: 0}
    assert round(recall_at_k([1], grades, k=10), 4) == round(2 / 3, 4)
    assert round(recall_at_k([2], grades, k=10), 4) == round(1 / 3, 4)
    assert recall_at_k([1, 2], grades, k=10) == 1.0
    assert recall_at_k([1], {1, 2}, k=10) == 0.5

    # Placing grade=2 before grade=1 achieves ideal nDCG=1.0
    assert ndcg_at_k([1, 2, 3], grades, k=10) == 1.0
    assert ndcg_at_k([2, 1, 3], grades, k=10) < 1.0

    assert mrr_at_k([3, 2, 1], grades, k=10) == 0.5
    assert mrr_at_k([3], grades, k=10) == 0.0
    assert hit_rate_at_k([3, 2], grades, k=10) == 1.0
    assert hit_rate_at_k([3], grades, k=10) == 0.0

    ci = bootstrap_ci([0.5, 0.75, 1.0, 0.8], n_boot=500, seed=7)
    assert ci["mean"] == round((0.5 + 0.75 + 1.0 + 0.8) / 4, 4)
    assert 0.5 <= ci["ci_low"] < ci["mean"] < ci["ci_high"] <= 1.0
    assert bootstrap_ci([0.8], n_boot=100) == {"mean": 0.8, "ci_low": 0.8, "ci_high": 0.8}


def test_pool_label_resume_and_evaluate_pipeline(tmp_path: Path):
    db = _seed_fixture_db()
    all_jobs = db.query(Job).order_by(Job.id).all()
    py_job_id = next(j.id for j in all_jobs if j.external_id == "f1")

    queries_path = tmp_path / "queries.json"
    pool_path = tmp_path / "pool.json"
    judgments_path = tmp_path / "judgments.json"
    results_json = tmp_path / "results.json"
    results_md = tmp_path / "RESULTS.md"

    queries = [
        {"id": "q1", "text": "Python FastAPI PostgreSQL backend", "filters": {"remote": True}},
        {
            "id": "q2",
            "text": "TypeScript React Next.js frontend",
            "filters": {"remote": True},
            "liked_job_ids": [py_job_id],
        },
    ]
    queries_path.write_text(json.dumps(queries), encoding="utf-8")

    pool = build_pool(db, queries_path=queries_path, output_path=pool_path, top_k=20)
    assert len(pool["queries"]) == 2
    assert set(pool["queries"][0]["retrievers"].keys()) == {"fts_only", "vector_only", "rrf"}
    assert set(pool["queries"][1]["retrievers"].keys()) == {
        "fts_only",
        "vector_only",
        "rrf",
        "rrf_personalised",
    }

    # First labeling session: judge 1 item then quit ("q")
    printed_lines: list[str] = []
    answers_iter = iter(["2", "q"])
    run_labeling(
        pool_path=pool_path,
        judgments_path=judgments_path,
        input_fn=lambda _p: next(answers_iter),
        output_fn=printed_lines.append,
        seed=123,
    )
    rendered = "\n".join(printed_lines)
    for secret_name in ("fts_only", "vector_only", "rrf_personalised", "retrieved_by"):
        assert secret_name not in rendered

    saved_partial = json.loads(judgments_path.read_text(encoding="utf-8"))["judgments"]
    assert len(saved_partial["q1"]) == 1

    # Resume labeling session: grade remaining candidates
    run_labeling(
        pool_path=pool_path,
        judgments_path=judgments_path,
        input_fn=lambda _p: "1",
        output_fn=lambda _s: None,
        seed=123,
    )
    saved_full = json.loads(judgments_path.read_text(encoding="utf-8"))["judgments"]
    assert len(saved_full["q1"]) == len(pool["queries"][0]["candidates"])
    assert len(saved_full["q2"]) == len(pool["queries"][1]["candidates"])

    report = evaluate_from_judgments(
        db=db,
        queries_path=queries_path,
        judgments_path=judgments_path,
        results_json_path=results_json,
        results_md_path=results_md,
        k=10,
    )
    assert len(report["per_query"]) == 2
    assert report["summary"]["rrf"]["n_queries"] == 2
    assert report["summary"]["rrf_personalised"]["n_queries"] == 1

    md_text = results_md.read_text(encoding="utf-8")
    assert "`fts_only`" in md_text
    assert "`vector_only`" in md_text
    assert "`rrf`" in md_text
    assert "`rrf_personalised`" in md_text
    assert "Recall@10 (95% CI)" in md_text

    parsed_filters = _parse_filters({"india_or_remote": True, "seniorities": ["intern", "junior"]})
    assert parsed_filters is not None
    assert parsed_filters.india_or_remote is True
    assert parsed_filters.seniorities == ["intern", "junior"]
    db.close()
