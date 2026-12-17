"""Build pooled top-20 evaluation candidates across retrievers for manual labeling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from sqlalchemy.orm import Session

from app.db import get_session_factory
from app.embeddings import embed_text
from app.llm import heuristic_parse_resume
from app.models import Job
from matching.rank import load_user_feedback_embeddings, rank_candidates
from matching.search import SearchFilters, hybrid_search

DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent / "queries.json"
DEFAULT_POOL_PATH = Path(__file__).resolve().parent / "pool.json"


def _parse_filters(raw: dict[str, Any] | None) -> SearchFilters | None:
    if not raw:
        return None
    raw_sens = raw.get("seniorities")
    if isinstance(raw_sens, str):
        seniorities = [s.strip().lower() for s in raw_sens.split(",") if s.strip()] or None
    elif isinstance(raw_sens, list):
        seniorities = [str(s).strip().lower() for s in raw_sens if str(s).strip()] or None
    else:
        seniorities = None
    return SearchFilters(
        remote=raw.get("remote"),
        location=raw.get("location"),
        salary_min=raw.get("salary_min"),
        seniority=raw.get("seniority"),
        seniorities=seniorities,
        india_or_remote=bool(raw.get("india_or_remote", False)),
    )


def _load_feedback_for_query(db: Session, query_item: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    liked: list[list[float]] = []
    disliked: list[list[float]] = []
    user_id = query_item.get("user_id")
    if user_id is not None:
        u_liked, u_disliked = load_user_feedback_embeddings(db, int(user_id))
        liked.extend(u_liked)
        disliked.extend(u_disliked)
    for jid in query_item.get("liked_job_ids") or []:
        job = db.get(Job, int(jid))
        if job and job.embedding:
            liked.append(list(job.embedding))
    for jid in query_item.get("disliked_job_ids") or []:
        job = db.get(Job, int(jid))
        if job and job.embedding:
            disliked.append(list(job.embedding))
    return liked, disliked


def build_pool(
    db: Session,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    output_path: Path = DEFAULT_POOL_PATH,
    top_k: int = 20,
) -> dict[str, Any]:
    """Run fts_only, vector_only, rrf, and rrf_personalised and save the union pool."""
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    pooled_queries: list[dict[str, Any]] = []

    for item in queries:
        qid = str(item["id"])
        text = str(item["text"])
        filters_dict = dict(item.get("filters") or {})
        sf = _parse_filters(filters_dict)
        q_vec = embed_text(text)

        skills = list(item.get("skills") or heuristic_parse_resume(text).skills)
        fts_cands = hybrid_search(db, query=text, filters=sf, top_k=top_k, candidate_pool=50, mode="fts")
        vec_cands = hybrid_search(db, query=text, query_embedding=q_vec, filters=sf, top_k=top_k, candidate_pool=50, mode="vector")
        rrf_cands = hybrid_search(db, query=text, query_embedding=q_vec, filters=sf, top_k=max(top_k, 50), candidate_pool=50, mode="hybrid")

        retriever_lists: dict[str, list[int]] = {
            "fts_only": [c.job.id for c in fts_cands[:top_k]],
            "vector_only": [c.job.id for c in vec_cands[:top_k]],
            "rrf": [c.job.id for c in rrf_cands[:top_k]],
        }

        jobs_by_id: dict[int, Job] = {}
        for c in [*fts_cands[:top_k], *vec_cands[:top_k], *rrf_cands[:top_k]]:
            jobs_by_id[c.job.id] = c.job

        liked_embs, disliked_embs = _load_feedback_for_query(db, item)
        if liked_embs or disliked_embs:
            ranked = rank_candidates(
                candidates=rrf_cands,
                resume_skills=skills,
                liked_embeddings=liked_embs,
                disliked_embeddings=disliked_embs,
                limit=top_k,
                use_personalisation=True,
            )
            retriever_lists["rrf_personalised"] = [m.job_id for m in ranked.matches]
            for m in ranked.matches:
                if m.job_id not in jobs_by_id:
                    job_obj = db.get(Job, m.job_id)
                    if job_obj is not None:
                        jobs_by_id[m.job_id] = job_obj

        retrieved_by: dict[int, list[str]] = {}
        for rname, jids in retriever_lists.items():
            for jid in jids:
                retrieved_by.setdefault(jid, []).append(rname)

        candidates_out: list[dict[str, Any]] = []
        for jid, job in jobs_by_id.items():
            candidates_out.append(
                {
                    "job_id": jid,
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "remote": job.remote,
                    "skills": list(job.skills or []),
                    "url": job.url,
                    "snippet": (job.description or "")[:400],
                    "retrieved_by": retrieved_by.get(jid, []),
                }
            )

        pooled_queries.append(
            {
                "id": qid,
                "text": text,
                "filters": filters_dict,
                "skills": skills,
                "retrievers": retriever_lists,
                "candidates": candidates_out,
            }
        )

    pool_payload = {"top_k": top_k, "queries": pooled_queries}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(pool_payload, indent=2), encoding="utf-8")
    return pool_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build top-20 candidate pool across retrievers.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_POOL_PATH)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        pool = build_pool(db, queries_path=args.queries, output_path=args.output, top_k=args.top_k)
        total_pairs = sum(len(q["candidates"]) for q in pool["queries"])
        print(f"Saved pool for {len(pool['queries'])} queries ({total_pairs} unique job-query pairs) to {args.output}")


if __name__ == "__main__":
    main()
