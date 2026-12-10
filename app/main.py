"""FastAPI application entrypoint and routes for SkillSignal."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from pypdf import PdfReader
from sqlalchemy.orm import Session

from agent.agent import run_agent_chat
from app.db import check_db_health, get_db, init_db
from app.embeddings import embed_text
from app.llm import parse_structured
from app.models import Feedback, Job, Resume, User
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
)
from ingestion.run import run_ingestion
from matching.rank import match_user_resume
from matching.search import SearchFilters


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="SkillSignal API",
    description="LLM job-matching agent over a live hybrid-search index",
    version="0.1.0",
    lifespan=lifespan,
)


def _extract_pdf_text(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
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


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    check_db_health(db)
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest_jobs(payload: IngestRequest | None = None, db: Session = Depends(get_db)) -> IngestResponse:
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
    user_id: int | None = Form(default=None),
    name: str = Form(default="candidate"),
    raw_text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
) -> ResumeUploadResponse:
    extracted = (raw_text or "").strip()
    if file is not None:
        content = await file.read()
        if file.filename and file.filename.lower().endswith(".pdf"):
            extracted = _extract_pdf_text(content)
        else:
            extracted = content.decode("utf-8", errors="ignore").strip()

    if not extracted:
        raise HTTPException(status_code=400, detail="Provide either resume text or a non-empty PDF/text file.")

    user = _get_or_create_user(db, user_id=user_id, name=name)
    parsed = parse_structured(
        prompt=extracted[:8000],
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
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> MatchResponse:
    filters = SearchFilters(remote=remote, location=location, salary_min=salary_min)
    try:
        ranked = match_user_resume(db=db, user_id=user_id, filters=filters, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return MatchResponse(
        user_id=user_id,
        matches=ranked.matches,
        one_skill_away_jobs=ranked.one_skill_away_jobs,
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
    _get_or_create_user(db, user_id=payload.user_id)
    return run_agent_chat(
        db=db,
        user_id=payload.user_id,
        message=payload.message,
        history=payload.history,
    )
