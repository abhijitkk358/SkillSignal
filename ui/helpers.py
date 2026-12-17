"""Pure presentation and state helpers for the SkillSignal Streamlit UI."""

from __future__ import annotations

import html
from typing import Any

SOURCE_LABELS: dict[str, str] = {
    "greenhouse": "Greenhouse",
    "lever": "Lever",
    "ashby": "Ashby",
    "smartrecruiters": "SmartRecruiters",
    "remotive": "Remotive",
    "adzuna": "Adzuna",
}

STARTER_PROMPTS: list[tuple[str, str]] = [
    ("Summarize resume", "What is my experience level and what skills do I have?"),
    ("One skill away", "Find remote Python roles I am one skill away from"),
    ("India fresher roles", "Match my resume against India or remote fresher roles"),
    ("Remote only", "Remember that I prefer remote only"),
]


def format_source_label(source: str | None) -> str:
    """Format an internal source string like 'greenhouse:stripe' into a clean badge label."""
    raw = (source or "unknown").strip()
    if ":" in raw:
        provider, company = raw.split(":", 1)
        p_label = SOURCE_LABELS.get(provider.lower(), provider.capitalize())
        return f"{p_label} · {company.capitalize()}"
    return SOURCE_LABELS.get(raw.lower(), raw.capitalize())


def format_salary_range(
    salary_min: int | None,
    salary_max: int | None,
    location: str | None = None,
    source: str | None = None,
) -> str:
    """Format annual salary cleanly in INR/LPA or USD when available."""
    if not salary_min and not salary_max:
        return ""
    loc_l = (location or "").lower()
    src_l = (source or "").lower()
    is_inr = src_l.startswith("adzuna:in") or any(
        k in loc_l for k in ("india", "bengaluru", "bangalore", "pune", "hyderabad", "mumbai", "delhi", "noida", "gurugram", "chennai")
    )

    def _fmt(val: int) -> str:
        if is_inr and val >= 100_000:
            return f"₹{val / 100_000:.1f}L"
        if is_inr:
            return f"₹{val:,}"
        if val >= 1_000:
            return f"${val // 1_000}k"
        return f"${val:,}"

    if salary_min and salary_max and salary_max > salary_min:
        return f"{_fmt(salary_min)}–{_fmt(salary_max)}/yr"
    val = salary_min or salary_max or 0
    return f"{_fmt(val)}+/yr"


def score_tier(final_score: float) -> tuple[str, str]:
    """Return (pct_label, accent_hex) for a ranked match score."""
    pct = max(0, min(100, int(round(final_score * 100))))
    if pct >= 75:
        return f"{pct}% Match", "#10B981"
    if pct >= 55:
        return f"{pct}% Match", "#6366F1"
    return f"{pct}% Match", "#F59E0B"


def render_skill_chips_html(skills: list[str], variant: str = "neutral", limit: int = 10) -> str:
    """Render HTML-escaped pill badges for skills."""
    if not skills:
        return '<span class="ss-chip ss-chip-muted">none</span>'
    cls = {
        "matched": "ss-chip ss-chip-matched",
        "missing": "ss-chip ss-chip-missing",
        "role": "ss-chip ss-chip-role",
    }.get(variant, "ss-chip")
    shown = [f'<span class="{cls}">{html.escape(str(s))}</span>' for s in skills[:limit]]
    if len(skills) > limit:
        shown.append(f'<span class="ss-chip ss-chip-muted">+{len(skills) - limit} more</span>')
    return " ".join(shown)


def toggle_saved_job(saved_jobs: dict[str, dict[str, Any]], job: dict[str, Any]) -> bool:
    """Toggle a job inside session saved_jobs dict; return True if now saved."""
    key = str(job["job_id"])
    if key in saved_jobs:
        del saved_jobs[key]
        return False
    saved_jobs[key] = {**job, "app_status": "Saved"}
    return True
