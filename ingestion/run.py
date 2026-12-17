"""Job ingestion runner: fetch -> hash -> skip unchanged -> parse -> embed -> upsert -> deactivate."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_session_factory, init_db
from app.embeddings import embed_texts
from app.llm import heuristic_parse_job, parse_structured
from app.models import Job
from app.schemas import JobParsed
from ingestion.sources import JobSource, RawJob, build_default_sources

logger = logging.getLogger(__name__)


@dataclass
class IngestionStats:
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    deactivated: int = 0
    failed_sources: list[str] = field(default_factory=list)


def compute_content_hash(raw: RawJob) -> str:
    payload = f"v2|{raw.title}|{raw.company}|{raw.location}|{raw.remote}|{raw.description}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_searchable_text(title: str, company: str, skills: list[str], location: str, description: str) -> str:
    return f"{title} {company} {' '.join(skills)} {location} {description[:3000]}"


_INDIA_PRIORITY_RE = re.compile(
    r"\b(?:india|bengaluru|bangalore|pune|hyderabad|mumbai|delhi|gurugram|noida|chennai)\b",
    re.I,
)
_FRESHER_PRIORITY_RE = re.compile(
    r"\b(?:intern|internship|fresher|junior|jr\.?|entry[- ]?level|new grad|graduate)\b",
    re.I,
)


def _interleave_by_source(items: list[tuple[RawJob, str, Job | None]]) -> list[tuple[RawJob, str, Job | None]]:
    """Round-robin interleave items by source, prioritizing India & fresher roles inside each bucket."""
    buckets: dict[str, list[tuple[RawJob, str, Job | None]]] = {}
    for entry in items:
        buckets.setdefault(entry[0].source, []).append(entry)
    for key, bucket in buckets.items():
        bucket.sort(
            key=lambda e: (
                0 if _INDIA_PRIORITY_RE.search(e[0].location or "") else 1,
                0 if _FRESHER_PRIORITY_RE.search(e[0].title or "") else 1,
                0 if e[0].remote else 1,
            )
        )
    ordered: list[tuple[RawJob, str, Job | None]] = []
    idx = 0
    while True:
        added = False
        for key in buckets:
            bucket = buckets[key]
            if idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def run_ingestion(
    db: Session,
    sources: list[JobSource] | None = None,
    max_llm_parse: int | None = None,
    use_llm: bool = True,
    max_jobs: int | None = None,
) -> IngestionStats:
    """Run one complete ingestion pass against all configured job sources."""
    settings = get_settings()
    llm_budget = max_llm_parse if max_llm_parse is not None else settings.max_llm_parse_jobs
    job_cap = max_jobs if max_jobs is not None else settings.max_ingest_jobs
    active_sources = sources if sources is not None else build_default_sources()

    raw_jobs: list[RawJob] = []
    succeeded_sources: set[str] = set()
    failed_sources: list[str] = []
    for src in active_sources:
        src_name = getattr(src, "source_name", "") or type(src).__name__
        try:
            result = src.fetch()
        except Exception as exc:
            logger.warning("Source %s raised during fetch: %s", src_name, exc)
            failed_sources.append(src_name)
            continue

        if not result.ok:
            logger.warning("Source %s failed fetch; existing jobs will not be deactivated", src_name)
            failed_sources.append(src_name)
            continue

        if src_name:
            succeeded_sources.add(src_name)
        for job in result.jobs:
            succeeded_sources.add(job.source)
        raw_jobs.extend(result.jobs)

    # Deduplicate by (source, external_id) within the fetched batch
    deduped: dict[tuple[str, str], RawJob] = {}
    for job in raw_jobs:
        deduped[(job.source, job.external_id)] = job

    stats = IngestionStats(fetched=len(deduped), failed_sources=failed_sources)
    now = datetime.now(timezone.utc)
    is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"

    existing_rows = db.execute(select(Job)).scalars().all()
    existing_by_key: dict[tuple[str, str], Job] = {(j.source, j.external_id): j for j in existing_rows}

    to_process: list[tuple[RawJob, str, Job | None]] = []
    seen_keys: set[tuple[str, str]] = set()

    for key, raw in deduped.items():
        seen_keys.add(key)
        content_hash = compute_content_hash(raw)
        existing = existing_by_key.get(key)
        if existing and existing.content_hash == content_hash:
            existing.is_active = True
            existing.fetched_at = now
            stats.skipped_unchanged += 1
            continue
        to_process.append((raw, content_hash, existing))

    if job_cap > 0 and len(to_process) > job_cap:
        to_process = _interleave_by_source(to_process)[:job_cap]

    # Parse changed/new jobs (cap LLM parsing at max_llm_parse to keep cost low)
    parsed_items: list[tuple[RawJob, str, Job | None, JobParsed]] = []
    llm_used = 0
    llm_active = use_llm and bool(settings.llm_api_key) and settings.llm_provider != "mock"
    for raw, content_hash, existing in to_process:
        if llm_active and llm_used < llm_budget:
            try:
                parsed = parse_structured(
                    prompt=f"Title: {raw.title}\nCompany: {raw.company}\nLocation: {raw.location}\nDescription:\n{raw.description[:5000]}",
                    schema_cls=JobParsed,
                    system_prompt="Extract structured job metadata including normalized lowercase technical skills.",
                    fallback_data={"title": raw.title, "location": raw.location, "remote": raw.remote},
                )
                llm_used += 1
            except Exception as exc:
                logger.warning("LLM parse failed for %s/%s, falling back to heuristic: %s", raw.source, raw.external_id, exc)
                if getattr(exc, "status_code", None) in (401, 403, 404):
                    logger.warning("Disabling LLM parsing for remainder of run due to status %s.", getattr(exc, "status_code", None))
                    llm_active = False
                parsed = heuristic_parse_job(raw.title, raw.description, raw.location, raw.remote)
        else:
            parsed = heuristic_parse_job(raw.title, raw.description, raw.location, raw.remote)

        if raw.salary_min and not parsed.salary_min:
            parsed.salary_min = raw.salary_min
        if raw.salary_max and not parsed.salary_max:
            parsed.salary_max = raw.salary_max
        parsed_items.append((raw, content_hash, existing, parsed))

    # Batch embed all new/updated jobs
    embed_inputs = [
        f"{parsed.title} at {raw.company}. Skills: {', '.join(parsed.skills)}. {raw.description[:2500]}"
        for raw, _, _, parsed in parsed_items
    ]
    vectors = embed_texts(embed_inputs) if embed_inputs else []

    for (raw, content_hash, existing, parsed), vec in zip(parsed_items, vectors):
        search_doc = _build_searchable_text(parsed.title, raw.company, parsed.skills, parsed.location, raw.description)
        tsv_val = func.to_tsvector("english", search_doc) if is_pg else search_doc.lower()

        if existing is not None:
            existing.title = parsed.title
            existing.company = raw.company
            existing.location = parsed.location
            existing.remote = parsed.remote
            existing.seniority = parsed.seniority
            existing.skills = parsed.skills
            existing.salary_min = parsed.salary_min
            existing.salary_max = parsed.salary_max
            existing.description = raw.description
            existing.url = raw.url
            existing.content_hash = content_hash
            existing.is_active = True
            existing.embedding = vec
            existing.tsv = tsv_val
            existing.fetched_at = now
            stats.updated += 1
        else:
            row = Job(
                source=raw.source,
                external_id=raw.external_id,
                title=parsed.title,
                company=raw.company,
                location=parsed.location,
                remote=parsed.remote,
                seniority=parsed.seniority,
                skills=parsed.skills,
                salary_min=parsed.salary_min,
                salary_max=parsed.salary_max,
                description=raw.description,
                url=raw.url,
                content_hash=content_hash,
                is_active=True,
                embedding=vec,
                tsv=tsv_val,
                fetched_at=now,
            )
            db.add(row)
            stats.inserted += 1

    # Only deactivate jobs belonging to sources that fetched successfully in this run
    if succeeded_sources:
        for key, existing in existing_by_key.items():
            if existing.source in succeeded_sources and key not in seen_keys and existing.is_active:
                existing.is_active = False
                stats.deactivated += 1

    db.commit()
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    init_db()
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        stats = run_ingestion(db)
        print(
            f"Ingestion complete: fetched={stats.fetched}, inserted={stats.inserted}, "
            f"updated={stats.updated}, skipped={stats.skipped_unchanged}, deactivated={stats.deactivated}"
        )


if __name__ == "__main__":
    main()
