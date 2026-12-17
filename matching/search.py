"""Hybrid job search combining full-text search, pgvector similarity, and RRF."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import and_, or_, select, text
from sqlalchemy.orm import Session

from app.embeddings import cosine_similarity, embed_text
from app.models import Job


INDIA_OR_REMOTE_KEYWORDS: tuple[str, ...] = (
    "india",
    "bengaluru",
    "bangalore",
    "pune",
    "hyderabad",
    "mumbai",
    "delhi",
    "gurugram",
    "noida",
    "chennai",
    "remote",
)


@dataclass
class SearchFilters:
    remote: bool | None = None
    location: str | None = None
    salary_min: int | None = None
    seniority: str | None = None
    seniorities: list[str] | None = None
    india_or_remote: bool = False


@dataclass
class SearchCandidate:
    job: Job
    search_score: float
    vector_rank: int | None = None
    fts_rank: int | None = None


def _tokenize(text_val: str) -> list[str]:
    return re.findall(r"[a-z0-9\+\#\.]{2,}", text_val.lower())


def _keyword_score(query_tokens: list[str], job: Job) -> float:
    if not query_tokens:
        return 0.0
    haystack = f"{job.title} {job.company} {' '.join(job.skills or [])} {job.description}".lower()
    title_skills = f"{job.title} {' '.join(job.skills or [])}".lower()
    score = 0.0
    for tok in set(query_tokens):
        if tok in title_skills:
            score += 3.0
        elif tok in haystack:
            score += 1.0
    return score


def reciprocal_rank_fusion(
    vector_ids: list[int],
    fts_ids: list[int],
    k: int = 60,
    mode: str = "hybrid",
) -> dict[int, float]:
    """Merge ranked ID lists using Reciprocal Rank Fusion normalized to [0, 1]."""
    scores: dict[int, float] = {}
    if mode in ("hybrid", "vector"):
        for rank, job_id in enumerate(vector_ids, start=1):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank)
    if mode in ("hybrid", "fts"):
        for rank, job_id in enumerate(fts_ids, start=1):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank)

    if not scores:
        return {}
    max_possible = (2.0 / (k + 1)) if mode == "hybrid" else (1.0 / (k + 1))
    return {jid: min(1.0, val / max_possible) for jid, val in scores.items()}


def _word_ilike_clause(column, keyword: str):
    """Cross-dialect whole-word case-insensitive match for location tokens (avoids e.g. 'Indiana' matching 'india')."""
    kw = keyword.strip().lower()
    patterns = [
        kw,
        f"{kw},%",
        f"{kw} %",
        f"{kw}/%",
        f"{kw}-%",
        f"{kw})%",
        f"%, {kw}",
        f"%, {kw},%",
        f"%, {kw} %",
        f"% {kw}",
        f"% {kw},%",
        f"% {kw} %",
        f"% {kw})%",
        f"%({kw}%",
        f"%/{kw}",
        f"%/{kw},%",
        f"%/{kw} %",
        f"%-{kw}",
        f"%-{kw} %",
    ]
    return or_(*(column.ilike(p) for p in patterns))


def _build_sql_filters(filters: SearchFilters | None):
    clauses = [Job.is_active.is_(True)]
    if filters is None:
        return clauses
    if filters.remote is True:
        clauses.append(Job.remote.is_(True))
    elif filters.remote is False:
        clauses.append(Job.remote.is_(False))
    if filters.location:
        clauses.append(Job.location.ilike(f"%{filters.location.strip()}%"))
    if filters.salary_min is not None:
        clauses.append(
            (Job.salary_max >= filters.salary_min) | (Job.salary_min >= filters.salary_min)
        )
    if filters.seniority:
        clauses.append(Job.seniority == filters.seniority.strip().lower())
    if filters.seniorities:
        norm_levels = [s.strip().lower() for s in filters.seniorities if s and s.strip()]
        if norm_levels:
            clauses.append(Job.seniority.in_(norm_levels))
    if filters.india_or_remote:
        loc_clauses = [_word_ilike_clause(Job.location, kw) for kw in INDIA_OR_REMOTE_KEYWORDS]
        clauses.append(or_(Job.remote.is_(True), *loc_clauses))
    return clauses


def _postgres_vector_top_k(
    db: Session,
    query_embedding: list[float],
    filters: SearchFilters | None,
    limit: int = 50,
) -> list[int]:
    clauses = _build_sql_filters(filters)
    stmt = (
        select(Job.id)
        .where(and_(*clauses, Job.embedding.is_not(None)))
        .order_by(Job.embedding.cosine_distance(query_embedding))
        .limit(limit)
    )
    return [row[0] for row in db.execute(stmt).all()]


def _build_or_tsquery(query: str, max_terms: int = 30) -> str:
    """Build a safe OR-joined tsquery string from query text, capped at max_terms."""
    if not query or not query.strip():
        return ""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _tokenize(query):
        cleaned = re.sub(r"\.{2,}", ".", re.sub(r"[^a-z0-9.]", "", tok)).strip(".")
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        terms.append(cleaned)
        if len(terms) >= max_terms:
            break
    return " | ".join(terms)


def _postgres_fts_top_k(
    db: Session,
    query: str,
    filters: SearchFilters | None,
    limit: int = 50,
) -> list[int]:
    ts_query_str = _build_or_tsquery(query)
    if not ts_query_str:
        return []
    clauses = _build_sql_filters(filters)
    stmt = (
        select(Job.id)
        .where(and_(*clauses, Job.tsv.is_not(None)))
        .where(text("tsv @@ to_tsquery('english', :q)").bindparams(q=ts_query_str))
        .order_by(text("ts_rank_cd(tsv, to_tsquery('english', :q)) DESC").bindparams(q=ts_query_str))
        .limit(limit)
    )
    return [row[0] for row in db.execute(stmt).all()]


def hybrid_search(
    db: Session,
    query: str,
    query_embedding: list[float] | None = None,
    filters: SearchFilters | None = None,
    top_k: int = 20,
    candidate_pool: int = 50,
    mode: str = "hybrid",
) -> list[SearchCandidate]:
    """Run vector + full-text search (top 50 each), merge via RRF, and return filtered jobs."""
    q_vec = (
        query_embedding
        if query_embedding is not None
        else (embed_text(query or "software engineer") if mode in ("hybrid", "vector") else [])
    )
    is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"

    if is_pg:
        vector_ids = _postgres_vector_top_k(db, q_vec, filters, limit=candidate_pool) if mode in ("hybrid", "vector") else []
        fts_ids = _postgres_fts_top_k(db, query, filters, limit=candidate_pool) if mode in ("hybrid", "fts") else []
        rrf_scores = reciprocal_rank_fusion(vector_ids, fts_ids, mode=mode)
        if not rrf_scores:
            return []
        jobs = db.execute(select(Job).where(Job.id.in_(list(rrf_scores.keys())))).scalars().all()
        job_map = {j.id: j for j in jobs}
    else:
        clauses = _build_sql_filters(filters)
        filtered_jobs = db.execute(select(Job).where(and_(*clauses))).scalars().all()
        if not filtered_jobs:
            return []

        vec_scored = sorted(
            ((cosine_similarity(q_vec, j.embedding), j.id) for j in filtered_jobs),
            key=lambda x: x[0],
            reverse=True,
        )
        vector_ids = [jid for _, jid in vec_scored[:candidate_pool]]

        q_tokens = _tokenize(query)
        fts_scored = sorted(
            ((_keyword_score(q_tokens, j), j.id) for j in filtered_jobs if _keyword_score(q_tokens, j) > 0),
            key=lambda x: x[0],
            reverse=True,
        )
        fts_ids = [jid for _, jid in fts_scored[:candidate_pool]]

        rrf_scores = reciprocal_rank_fusion(vector_ids, fts_ids, mode=mode)
        job_map = {j.id: j for j in filtered_jobs}

    vec_rank_map = {jid: idx for idx, jid in enumerate(vector_ids, start=1)}
    fts_rank_map = {jid: idx for idx, jid in enumerate(fts_ids, start=1)}

    sorted_ids = sorted(rrf_scores.keys(), key=lambda jid: rrf_scores[jid], reverse=True)[:top_k]
    return [
        SearchCandidate(
            job=job_map[jid],
            search_score=round(rrf_scores[jid], 6),
            vector_rank=vec_rank_map.get(jid),
            fts_rank=fts_rank_map.get(jid),
        )
        for jid in sorted_ids
        if jid in job_map
    ]
