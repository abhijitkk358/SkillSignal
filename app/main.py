"""FastAPI application entrypoint and routes for SkillSignal."""

from __future__ import annotations

import hmac
import io
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from sqlalchemy import func
from sqlalchemy.orm import Session

from agent.agent import run_agent_chat
from app.config import get_settings
from app.db import check_db_health, get_db, init_db
from app.embeddings import embed_text, validate_embedding_dimension
from app.limits import chat_counter, rate_limiter
from app.llm import parse_structured
from app.models import Feedback, Job, Resume, User, UserMemory
from app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    IngestResponse,
    MatchResponse,
    ResumeParsed,
    ResumeUploadResponse,
    StatsResponse,
    UserExportResponse,
)
from ingestion.run import run_ingestion
from matching.rank import match_user_resume, top_skills_to_learn
from matching.search import SearchFilters


logger = logging.getLogger("skillsignal")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    logger.info(
        "SkillSignal startup: llm_provider=%s llm_model=%s embedding_provider=%s embedding_model=%s embedding_dim=%d",
        settings.llm_provider,
        settings.llm_model,
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_dim,
    )
    init_db()
    validate_embedding_dimension()
    yield


app = FastAPI(
    title="SkillSignal API",
    description="LLM job-matching agent over a live hybrid-search index",
    version="0.1.0",
    lifespan=lifespan,
)

_cors_origins = list(get_settings().cors_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


MAX_RESUME_BYTES = 2 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_RESUME_TEXT_CHARS = 8000
ALLOWED_RESUME_TYPES = {"application/pdf", "text/plain"}


def _extract_pdf_text(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise HTTPException(
            status_code=400,
            detail=f"PDF exceeds maximum of {MAX_PDF_PAGES} pages.",
        )
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def _get_or_create_user(db: Session, user_id: int | None, name: str = "candidate") -> User:
    if user_id is not None:
        user = db.get(User, user_id)
        if user is not None:
            return user
        user = User(id=user_id, name=name)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    user = User(name=name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_current_user(
    x_user_id: int | None = Header(default=None, alias="X-User-Id"),
    user_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> User:
    resolved_id = x_user_id if x_user_id is not None else user_id
    if resolved_id is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    user = db.get(User, resolved_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"User {resolved_id} not found")
    return user


def _require_admin_key(x_admin_key: str | None) -> None:
    settings = get_settings()
    if (
        not settings.admin_api_key
        or not x_admin_key
        or not hmac.compare_digest(x_admin_key, settings.admin_api_key)
    ):
        raise HTTPException(status_code=403, detail="Admin key missing, invalid, or endpoint disabled.")


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    check_db_health(db)
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse)
def get_stats(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    db: Session = Depends(get_db),
) -> StatsResponse:
    _require_admin_key(x_admin_key)
    users_count = db.query(func.count(User.id)).scalar() or 0
    resumes_count = db.query(func.count(Resume.id)).scalar() or 0
    active_jobs_count = db.query(func.count(Job.id)).filter(Job.is_active.is_(True)).scalar() or 0
    return StatsResponse(
        users=int(users_count),
        resumes=int(resumes_count),
        chats=chat_counter.current_count(),
        active_jobs=int(active_jobs_count),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_jobs(
    payload: IngestRequest | None = None,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    db: Session = Depends(get_db),
) -> IngestResponse:
    _require_admin_key(x_admin_key)
    req = payload or IngestRequest()
    stats = run_ingestion(db=db, max_llm_parse=req.max_llm_parse, use_llm=req.use_llm)
    return IngestResponse(
        fetched=stats.fetched,
        inserted=stats.inserted,
        updated=stats.updated,
        skipped_unchanged=stats.skipped_unchanged,
        deactivated=stats.deactivated,
        failed_sources=stats.failed_sources,
    )


@app.post("/resume", response_model=ResumeUploadResponse)
async def upload_resume(
    request: Request,
    user_id: int | None = Form(default=None),
    name: str = Form(default="candidate"),
    raw_text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
) -> ResumeUploadResponse:
    settings = get_settings()
    client_ip = request.client.host if request.client else "unknown"
    rl_key = f"resume:{user_id}" if user_id is not None else f"resume:ip:{client_ip}"
    rate_limiter.check(rl_key, settings.rate_limit_resume_per_hour)

    extracted = (raw_text or "").strip()
    if file is not None:
        ctype = (file.content_type or "").split(";")[0].strip().lower()
        filename = (file.filename or "").lower()
        is_allowed_octet = ctype == "application/octet-stream" and filename.endswith((".pdf", ".txt"))
        if ctype not in ALLOWED_RESUME_TYPES and not is_allowed_octet:
            raise HTTPException(
                status_code=415,
                detail="Unsupported content type; only PDF and plain text files are allowed.",
            )

        content = await file.read(MAX_RESUME_BYTES + 1)
        if len(content) > MAX_RESUME_BYTES:
            raise HTTPException(status_code=413, detail="Resume file exceeds 2 MB limit.")

        if ctype == "application/pdf" or filename.endswith(".pdf"):
            extracted = _extract_pdf_text(content)
        else:
            extracted = content.decode("utf-8", errors="ignore").strip()

    if not extracted:
        raise HTTPException(status_code=400, detail="Provide either resume text or a non-empty PDF/text file.")

    extracted = extracted[:MAX_RESUME_TEXT_CHARS]
    user = _get_or_create_user(db, user_id=user_id, name=name)
    parsed = parse_structured(
        prompt=extracted,
        schema_cls=ResumeParsed,
        system_prompt="Extract candidate technical skills, years of experience, roles, and preferred locations.",
    )
    embed_str = f"Roles: {', '.join(parsed.roles)}. Skills: {', '.join(parsed.skills)}. {extracted[:2500]}"
    vec = embed_text(embed_str)

    resume = Resume(
        user_id=user.id,
        raw_text=extracted,
        parsed=parsed.model_dump(),
        embedding=vec,
    )
    db.add(resume)
    db.commit()
    db.refresh(resume)

    return ResumeUploadResponse(user_id=user.id, resume_id=resume.id, parsed=parsed)


@app.get("/match/{user_id}", response_model=MatchResponse)
def get_matches(
    user_id: int,
    remote: bool | None = Query(default=None),
    location: str | None = Query(default=None),
    salary_min: int | None = Query(default=None),
    seniorities: str | None = Query(default=None),
    india_or_remote: bool = Query(default=False),
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> MatchResponse:
    parsed_seniorities = [s.strip().lower() for s in seniorities.split(",") if s.strip()] if seniorities else None
    filters = SearchFilters(
        remote=remote,
        location=location,
        salary_min=salary_min,
        seniorities=parsed_seniorities,
        india_or_remote=india_or_remote,
    )
    try:
        ranked = match_user_resume(db=db, user_id=user_id, filters=filters, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return MatchResponse(
        user_id=user_id,
        matches=ranked.matches,
        one_skill_away_jobs=ranked.one_skill_away_jobs,
        top_skills_to_learn=top_skills_to_learn(ranked.matches, top_n=3),
    )


@app.post("/feedback", response_model=FeedbackResponse)
def post_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)) -> FeedbackResponse:
    _get_or_create_user(db, user_id=payload.user_id)
    job = db.get(Job, payload.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {payload.job_id} not found")

    existing = (
        db.query(Feedback)
        .filter(Feedback.user_id == payload.user_id, Feedback.job_id == payload.job_id)
        .one_or_none()
    )
    if existing is not None:
        existing.signal = payload.signal
    else:
        db.add(Feedback(user_id=payload.user_id, job_id=payload.job_id, signal=payload.signal))
    db.commit()

    return FeedbackResponse(
        status="recorded",
        user_id=payload.user_id,
        job_id=payload.job_id,
        signal=payload.signal,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    settings = get_settings()
    rate_limiter.check(f"chat:{payload.user_id}", settings.rate_limit_chat_per_hour)
    _get_or_create_user(db, user_id=payload.user_id)
    resp = run_agent_chat(
        db=db,
        user_id=payload.user_id,
        message=payload.message,
        history=payload.history,
    )
    chat_counter.record(1)
    return resp


@app.get("/me/export", response_model=UserExportResponse)
def export_my_data(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserExportResponse:
    resumes = (
        db.query(Resume)
        .filter(Resume.user_id == current_user.id)
        .order_by(Resume.id.asc())
        .all()
    )
    feedback_rows = (
        db.query(Feedback)
        .filter(Feedback.user_id == current_user.id)
        .order_by(Feedback.id.asc())
        .all()
    )
    memory = (
        db.query(UserMemory)
        .filter(UserMemory.user_id == current_user.id)
        .one_or_none()
    )
    return UserExportResponse(
        user={
            "id": current_user.id,
            "name": current_user.name,
            "created_at": current_user.created_at.isoformat(),
        },
        resumes=[
            {
                "id": r.id,
                "raw_text": r.raw_text,
                "parsed": r.parsed,
                "created_at": r.created_at.isoformat(),
            }
            for r in resumes
        ],
        feedback=[
            {
                "id": f.id,
                "job_id": f.job_id,
                "signal": f.signal,
                "created_at": f.created_at.isoformat(),
            }
            for f in feedback_rows
        ],
        memory=(
            {
                "preferences": memory.preferences,
                "summary": memory.summary,
                "updated_at": memory.updated_at.isoformat(),
            }
            if memory is not None
            else None
        ),
    )


@app.delete("/me")
def delete_my_data(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    uid = current_user.id
    db.delete(current_user)
    db.commit()
    return {"status": "deleted", "user_id": uid}
