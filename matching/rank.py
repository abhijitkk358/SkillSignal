"""Personalised ranking, skill overlap, feedback boost, and one-skill-away detection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings import cosine_similarity
from app.models import Feedback, Job, Resume
from app.schemas import JobMatchItem
from app.skills import normalize_skill
from matching.search import SearchCandidate, SearchFilters, hybrid_search


@dataclass
class RankedJobResult:
    matches: list[JobMatchItem]
    one_skill_away_jobs: list[JobMatchItem]


def top_skills_to_learn(matches: list[JobMatchItem], top_n: int = 3) -> list[dict[str, Any]]:
    """Return the most frequent missing skills across a list of matched jobs."""
    counts: Counter[str] = Counter()
    for item in matches:
        for skill in set(item.missing_skills or []):
            counts[skill] += 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]
    return [{"skill": skill, "count": count} for skill, count in ranked]


def compute_skill_overlap(resume_skills: list[str], job_skills: list[str]) -> tuple[float, list[str], list[str]]:
    """Return (overlap_ratio, matched_skills, missing_skills) for a job's required skills."""
    r_set = {normalize_skill(s) for s in (resume_skills or []) if normalize_skill(s)}
    j_list: list[str] = []
    seen: set[str] = set()
    for s in job_skills or []:
        norm = normalize_skill(s)
        if norm and norm not in seen:
            seen.add(norm)
            j_list.append(norm)
    if not j_list:
        return 0.0, [], []

    matched = [s for s in j_list if s in r_set]
    missing = [s for s in j_list if s not in r_set]
    ratio = len(matched) / len(j_list)
    return ratio, matched, missing


def compute_feedback_boost(
    job_embedding: list[float] | None,
    liked_embeddings: list[list[float]],
    disliked_embeddings: list[list[float]],
) -> float:
    """Compute similarity to liked jobs minus similarity to disliked/skipped jobs."""
    if not job_embedding:
        return 0.0
    liked_sim = (
        sum(cosine_similarity(job_embedding, emb) for emb in liked_embeddings) / len(liked_embeddings)
        if liked_embeddings
        else 0.0
    )
    disliked_sim = (
        sum(cosine_similarity(job_embedding, emb) for emb in disliked_embeddings) / len(disliked_embeddings)
        if disliked_embeddings
        else 0.0
    )
    return max(-1.0, min(1.0, liked_sim - disliked_sim))


def load_user_feedback_embeddings(
    db: Session,
    user_id: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Load embeddings of jobs the user gave thumbs up (+1) or thumbs down (-1)."""
    rows = db.execute(
        select(Feedback.signal, Job.embedding)
        .join(Job, Job.id == Feedback.job_id)
        .where(Feedback.user_id == user_id, Job.embedding.is_not(None))
    ).all()

    liked: list[list[float]] = []
    disliked: list[list[float]] = []
    for signal, emb in rows:
        if emb is None:
            continue
        if signal > 0:
            liked.append(list(emb))
        elif signal < 0:
            disliked.append(list(emb))
    return liked, disliked


def rank_candidates(
    candidates: list[SearchCandidate],
    resume_skills: list[str],
    liked_embeddings: list[list[float]],
    disliked_embeddings: list[list[float]],
    limit: int = 10,
    use_personalisation: bool = True,
) -> RankedJobResult:
    """Apply SkillSignal scoring formula and identify one-skill-away jobs."""
    scored: list[JobMatchItem] = []

    for cand in candidates:
        job = cand.job
        overlap, matched, missing = compute_skill_overlap(resume_skills, job.skills or [])
        boost = (
            compute_feedback_boost(job.embedding, liked_embeddings, disliked_embeddings)
            if use_personalisation
            else 0.0
        )

        if use_personalisation:
            final_score = 0.6 * cand.search_score + 0.3 * overlap + 0.1 * boost
        else:
            final_score = cand.search_score

        one_skill = missing[0] if len(missing) == 1 else None
        scored.append(
            JobMatchItem(
                job_id=job.id,
                source=job.source,
                title=job.title,
                company=job.company,
                location=job.location,
                remote=job.remote,
                seniority=job.seniority,
                skills=list(job.skills or []),
                salary_min=job.salary_min,
                salary_max=job.salary_max,
                url=job.url,
                search_score=round(cand.search_score, 4),
                skill_overlap=round(overlap, 4),
                feedback_boost=round(boost, 4),
                final_score=round(final_score, 4),
                matched_skills=matched,
                missing_skills=missing,
                one_skill_away=one_skill,
            )
        )

    scored.sort(key=lambda item: item.final_score, reverse=True)

    # One-skill-away: jobs with high search score where exactly one required skill is missing
    search_scores = [item.search_score for item in scored]
    threshold = (max(search_scores) * 0.5) if search_scores else 0.0
    one_skill_away_jobs = [
        item
        for item in scored
        if item.one_skill_away is not None and item.search_score >= threshold
    ][:limit]

    return RankedJobResult(
        matches=scored[:limit],
        one_skill_away_jobs=one_skill_away_jobs,
    )


def match_user_resume(
    db: Session,
    user_id: int,
    filters: SearchFilters | None = None,
    limit: int = 10,
    mode: str = "hybrid",
    use_personalisation: bool = True,
) -> RankedJobResult:
    """Match a user's latest resume against active jobs with hybrid search + ranking."""
    resume = db.execute(
        select(Resume)
        .where(Resume.user_id == user_id)
        .order_by(Resume.created_at.desc(), Resume.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if resume is None:
        raise ValueError(f"No resume found for user_id={user_id}")

    parsed = resume.parsed or {}
    resume_skills: list[str] = list(parsed.get("skills") or [])
    roles: list[str] = list(parsed.get("roles") or [])
    query_text = " ".join([*roles, *resume_skills]).strip() or resume.raw_text[:500]

    candidates = hybrid_search(
        db=db,
        query=query_text,
        query_embedding=resume.embedding,
        filters=filters,
        top_k=50,
        candidate_pool=50,
        mode=mode,
    )
    liked_embs, disliked_embs = load_user_feedback_embeddings(db, user_id)
    return rank_candidates(
        candidates=candidates,
        resume_skills=resume_skills,
        liked_embeddings=liked_embs,
        disliked_embeddings=disliked_embs,
        limit=limit,
        use_personalisation=use_personalisation,
    )
