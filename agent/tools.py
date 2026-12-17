"""Five agent tool functions and OpenAI-compatible JSON schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Job, Resume, User, UserMemory
from matching.rank import compute_skill_overlap, match_user_resume
from matching.search import SearchFilters, hybrid_search

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search active jobs in the index using hybrid full-text + vector search and optional SQL filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords or role description"},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "remote": {"type": "boolean"},
                            "location": {"type": "string"},
                            "salary_min": {"type": "integer"},
                            "seniority": {"type": "string"},
                            "seniorities": {
                                "type": "string",
                                "description": "Comma-separated seniority levels, e.g. 'intern,junior,mid'",
                            },
                            "india_or_remote": {
                                "type": "boolean",
                                "description": "Match jobs located in India or remote",
                            },
                        },
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_resume",
            "description": "Match the authenticated user's latest uploaded resume against active jobs with personalised ranking and one-skill-away detection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "remote": {"type": "boolean", "description": "Optional remote filter from user memory or request"},
                    "location": {"type": "string"},
                    "salary_min": {"type": "integer"},
                    "seniority": {"type": "string"},
                    "seniorities": {
                        "type": "string",
                        "description": "Comma-separated seniority levels, e.g. 'intern,junior,mid'",
                    },
                    "india_or_remote": {
                        "type": "boolean",
                        "description": "Match jobs located in India or remote",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill_gap",
            "description": "Compare the authenticated user's resume skills against a specific job's required skills.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "integer"},
                },
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_my_resume",
            "description": "Read the authenticated user's latest uploaded resume skills, roles, years of experience, preferred locations, and text.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_preference",
            "description": "Save a persistent user job preference (e.g., remote_only=true, salary_min=120000, preferred_location='NYC') into user memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {
                        "type": "string",
                        "description": "Preference value (e.g. 'true', 'false', '120000', or 'NYC')",
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
]


def _serialize_job(job: Job, score: float | None = None) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "remote": job.remote,
        "seniority": job.seniority,
        "skills": list(job.skills or []),
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "url": job.url,
        "score": round(score, 4) if score is not None else None,
    }


def _parse_seniorities(raw: Any) -> list[str] | None:
    if not raw:
        return None
    if isinstance(raw, list):
        vals = [str(s).strip().lower() for s in raw if str(s).strip()]
    else:
        vals = [s.strip().lower() for s in str(raw).split(",") if s.strip()]
    return vals or None


def tool_search_jobs(db: Session, query: str, filters: dict[str, Any] | None = None, limit: int = 10) -> dict[str, Any]:
    f = filters or {}
    sf = SearchFilters(
        remote=f.get("remote"),
        location=f.get("location"),
        salary_min=f.get("salary_min"),
        seniority=f.get("seniority"),
        seniorities=_parse_seniorities(f.get("seniorities")),
        india_or_remote=bool(f.get("india_or_remote", False)),
    )
    candidates = hybrid_search(db=db, query=query, filters=sf, top_k=limit)
    jobs = [_serialize_job(c.job, c.search_score) for c in candidates]
    return {"count": len(jobs), "jobs": jobs}


def tool_match_resume(
    db: Session,
    user_id: int,
    remote: bool | None = None,
    location: str | None = None,
    salary_min: int | None = None,
    seniority: str | None = None,
    seniorities: Any = None,
    india_or_remote: bool = False,
) -> dict[str, Any]:
    sf = SearchFilters(
        remote=remote,
        location=location,
        salary_min=salary_min,
        seniority=seniority,
        seniorities=_parse_seniorities(seniorities),
        india_or_remote=bool(india_or_remote),
    )
    try:
        ranked = match_user_resume(db=db, user_id=user_id, filters=sf, limit=10)
    except ValueError as exc:
        return {"error": str(exc), "matches": [], "one_skill_away_jobs": []}
    return {
        "matches": [m.model_dump() for m in ranked.matches],
        "one_skill_away_jobs": [m.model_dump() for m in ranked.one_skill_away_jobs],
    }


def tool_get_my_resume(db: Session, user_id: int) -> dict[str, Any]:
    resume = db.execute(
        select(Resume)
        .where(Resume.user_id == user_id)
        .order_by(Resume.created_at.desc(), Resume.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if resume is None:
        return {"error": "No uploaded resume found for your session yet."}
    return {
        "resume_id": resume.id,
        "parsed": dict(resume.parsed or {}),
        "raw_text": (resume.raw_text or "")[:4000],
    }


def tool_skill_gap(db: Session, user_id: int, job_id: int) -> dict[str, Any]:
    resume = db.execute(
        select(Resume)
        .where(Resume.user_id == user_id)
        .order_by(Resume.created_at.desc(), Resume.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if resume is None:
        return {"error": f"No resume found for user_id={user_id}"}

    job = db.get(Job, job_id)
    if job is None:
        return {"error": f"Job not found for job_id={job_id}"}

    resume_skills = list((resume.parsed or {}).get("skills") or [])
    overlap, matched, missing = compute_skill_overlap(resume_skills, list(job.skills or []))
    return {
        "job": _serialize_job(job),
        "overlap_score": round(overlap, 4),
        "matched_skills": matched,
        "missing_skills": missing,
        "one_skill_away": missing[0] if len(missing) == 1 else None,
    }


def _coerce_pref_value(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        lowered = stripped.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if stripped.isdigit():
            return int(stripped)
    return value


def tool_save_preference(db: Session, user_id: int, key: str, value: Any) -> dict[str, Any]:
    user = db.get(User, user_id)
    if user is None:
        user = User(id=user_id, name=f"user-{user_id}")
        db.add(user)
        db.flush()

    memory = db.execute(select(UserMemory).where(UserMemory.user_id == user_id)).scalar_one_or_none()
    if memory is None:
        memory = UserMemory(user_id=user_id, preferences={}, summary="")
        db.add(memory)

    prefs = dict(memory.preferences or {})
    norm_key = "salary_min" if key == "min_salary" else key
    prefs[norm_key] = _coerce_pref_value(value)
    memory.preferences = prefs
    memory.summary = "; ".join(f"{k}: {v}" for k, v in sorted(prefs.items()))
    memory.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"saved": True, "preferences": prefs, "summary": memory.summary}


def execute_tool(db: Session, name: str, arguments: dict[str, Any], default_user_id: int) -> dict[str, Any]:
    """Dispatch a tool call by name, always bound to default_user_id."""
    if name == "search_jobs":
        return tool_search_jobs(
            db=db,
            query=str(arguments.get("query", "")),
            filters=arguments.get("filters") or {},
        )
    if name == "match_resume":
        return tool_match_resume(
            db=db,
            user_id=default_user_id,
            remote=arguments.get("remote"),
            location=arguments.get("location"),
            salary_min=arguments.get("salary_min"),
            seniority=arguments.get("seniority"),
            seniorities=arguments.get("seniorities"),
            india_or_remote=bool(arguments.get("india_or_remote", False)),
        )
    if name == "get_my_resume":
        return tool_get_my_resume(db=db, user_id=default_user_id)
    if name == "skill_gap":
        return tool_skill_gap(
            db=db,
            user_id=default_user_id,
            job_id=int(arguments["job_id"]),
        )
    if name == "save_preference":
        return tool_save_preference(
            db=db,
            user_id=default_user_id,
            key=str(arguments["key"]),
            value=arguments["value"],
        )
    return {"error": f"Unknown tool: {name}"}
