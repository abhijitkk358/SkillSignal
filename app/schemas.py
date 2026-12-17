"""Pydantic schemas for structured LLM outputs and FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.skills import normalize_skill


class JobParsed(BaseModel):
    """Structured extraction schema for a job posting."""

    title: str = Field(..., description="Normalized job title")
    skills: list[str] = Field(
        default_factory=list,
        description="Normalized list of core technical skills required for the role",
    )
    seniority: str = Field(
        default="mid",
        description="Seniority level: intern, junior, mid, senior, staff, lead, or unknown",
    )
    salary_min: int | None = Field(default=None, description="Minimum annual salary in USD if stated")
    salary_max: int | None = Field(default=None, description="Maximum annual salary in USD if stated")
    location: str = Field(default="Unspecified", description="Primary job location")
    remote: bool = Field(default=False, description="Whether the role supports remote work")

    @field_validator("skills", mode="before")
    @classmethod
    def normalize_skills(cls, value: Any) -> list[str]:
        if not value:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for item in value:
            cleaned = normalize_skill(str(item))
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out[:25]

    @field_validator("seniority", mode="before")
    @classmethod
    def normalize_seniority(cls, value: Any) -> str:
        allowed = {"intern", "junior", "mid", "senior", "staff", "lead", "unknown"}
        cleaned = str(value or "mid").strip().lower()
        return cleaned if cleaned in allowed else "mid"


class ResumeParsed(BaseModel):
    """Structured extraction schema for an uploaded resume."""

    skills: list[str] = Field(
        default_factory=list,
        description="Normalized technical and domain skills from the resume",
    )
    years_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Approximate total years of relevant experience",
    )
    roles: list[str] = Field(
        default_factory=list,
        description="Target or past role titles",
    )
    preferred_locations: list[str] = Field(
        default_factory=list,
        description="Preferred work locations or 'remote'",
    )

    @field_validator("skills", mode="before")
    @classmethod
    def normalize_skills(cls, value: Any) -> list[str]:
        if not value:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for item in value:
            cleaned = normalize_skill(str(item))
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out[:40]


class ResumeUploadResponse(BaseModel):
    user_id: int
    resume_id: int
    parsed: ResumeParsed


class JobMatchItem(BaseModel):
    job_id: int
    source: str
    title: str
    company: str
    location: str | None
    remote: bool
    seniority: str | None
    skills: list[str]
    salary_min: int | None
    salary_max: int | None
    url: str
    search_score: float
    skill_overlap: float
    feedback_boost: float
    final_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    one_skill_away: str | None = None


class MatchResponse(BaseModel):
    user_id: int
    matches: list[JobMatchItem]
    one_skill_away_jobs: list[JobMatchItem]
    top_skills_to_learn: list[dict[str, Any]] = Field(default_factory=list)


class GuestAuthRequest(BaseModel):
    name: str = Field(default="guest", min_length=1, max_length=120)


class GuestAuthResponse(BaseModel):
    user_id: int
    access_token: str
    token_type: str = "bearer"


class FeedbackRequest(BaseModel):
    job_id: int
    signal: Literal[1, -1]


class FeedbackResponse(BaseModel):
    status: str
    user_id: int
    job_id: int
    signal: int


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list)

    @field_validator("history", mode="after")
    @classmethod
    def cap_history(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        return value[-10:]


class ToolCallTrace(BaseModel):
    tool: str
    arguments: dict[str, Any]
    result_summary: str


class ChatResponse(BaseModel):
    user_id: int
    answer: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    referenced_jobs: list[dict[str, Any]] = Field(default_factory=list)
    memory: dict[str, Any] = Field(default_factory=dict)
    limited_mode: bool = False
    grounded: bool = True
    removed_links: int = 0
    violations: list[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    max_llm_parse: int = Field(default=500, ge=0, le=2000)
    use_llm: bool = True
    max_jobs: int | None = Field(default=None, ge=1, le=2000)


class IngestResponse(BaseModel):
    fetched: int
    inserted: int
    updated: int
    skipped_unchanged: int
    deactivated: int
    failed_sources: list[str] = Field(default_factory=list)


class UserExportResponse(BaseModel):
    user: dict[str, Any]
    resumes: list[dict[str, Any]]
    feedback: list[dict[str, Any]]
    memory: dict[str, Any] | None = None


class StatsResponse(BaseModel):
    users: int
    resumes: int
    chats: int
    active_jobs: int
    india_jobs: int = 0
    fresher_jobs: int = 0
