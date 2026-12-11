"""Public job-board source adapters (Greenhouse, Lever, Remotive)."""

from __future__ import annotations

import html
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx
from bs4 import BeautifulSoup

from app.config import get_settings

logger = logging.getLogger(__name__)

GREENHOUSE_COMPANIES: list[str] = [
    "stripe",
    "discord",
    "figma",
    "databricks",
    "anthropic",
    "scaleai",
    "cloudflare",
    "airtable",
    "duolingo",
    "brex",
    "gusto",
    "coinbase",
    "robinhood",
    "reddit",
    "gitlab",
    "canonical",
    "mixpanel",
    "twitch",
]

LEVER_COMPANIES: list[str] = [
    "palantir",
    "zoox",
    "paytm",
    "meesho",
    "cred",
]


def clean_html(raw_html: str | None) -> str:
    """Convert HTML job descriptions into clean readable plain text."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html[:40000])
    soup = BeautifulSoup(unescaped, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


@dataclass
class RawJob:
    source: str
    external_id: str
    title: str
    company: str
    location: str
    remote: bool
    description: str
    url: str
    salary_min: int | None = None
    salary_max: int | None = None


@dataclass
class FetchResult:
    jobs: list[RawJob] = field(default_factory=list)
    ok: bool = True


class JobSource(ABC):
    """Abstract interface for a job board adapter."""

    source_name: str = ""

    @abstractmethod
    def fetch(self) -> FetchResult:
        """Fetch raw job postings from the external source."""


class GreenhouseSource(JobSource):
    """Adapter for Greenhouse public board API."""

    def __init__(self, company: str, timeout: float = 15.0):
        self.company = company
        self.source_name = f"greenhouse:{company}"
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        url = f"https://boards-api.greenhouse.io/v1/boards/{self.company}/jobs?content=true"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Greenhouse %s returned status %s", self.company, resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
        except Exception as exc:
            logger.warning("Greenhouse %s fetch failed: %s", self.company, exc)
            return FetchResult(jobs=[], ok=False)

        jobs: list[RawJob] = []
        for item in data.get("jobs", []):
            loc = (item.get("location") or {}).get("name") or "Unspecified"
            desc = clean_html(item.get("content"))
            title = (item.get("title") or "").strip()
            if not title or not desc:
                continue
            is_remote = "remote" in loc.lower()
            jobs.append(
                RawJob(
                    source=self.source_name,
                    external_id=str(item.get("id")),
                    title=title,
                    company=self.company.capitalize(),
                    location=loc,
                    remote=is_remote,
                    description=desc,
                    url=item.get("absolute_url") or "",
                )
            )
        if not jobs:
            logger.warning("Greenhouse %s returned 0 jobs; skipping", self.company)
        return FetchResult(jobs=jobs, ok=True)


class LeverSource(JobSource):
    """Adapter for Lever public postings API."""

    def __init__(self, company: str, timeout: float = 15.0):
        self.company = company
        self.source_name = f"lever:{company}"
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        url = f"https://api.lever.co/v0/postings/{self.company}?mode=json"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Lever %s returned status %s", self.company, resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
        except Exception as exc:
            logger.warning("Lever %s fetch failed: %s", self.company, exc)
            return FetchResult(jobs=[], ok=False)

        if not isinstance(data, list):
            logger.warning("Lever %s returned unexpected payload type %s", self.company, type(data).__name__)
            return FetchResult(jobs=[], ok=False)

        jobs: list[RawJob] = []
        for item in data:
            cats = item.get("categories") or {}
            loc = cats.get("location") or "Unspecified"
            workplace = str(item.get("workplaceType") or "").lower()
            desc_parts = [clean_html(item.get("descriptionPlain") or item.get("description"))]
            for lst in item.get("lists") or []:
                desc_parts.append(f"{lst.get('text', '')}: {clean_html(lst.get('content', ''))}")
            desc = " ".join(p for p in desc_parts if p).strip()
            title = (item.get("text") or "").strip()
            if not title or not desc:
                continue
            is_remote = workplace == "remote" or "remote" in loc.lower()
            jobs.append(
                RawJob(
                    source=self.source_name,
                    external_id=str(item.get("id")),
                    title=title,
                    company=self.company.capitalize(),
                    location=loc,
                    remote=is_remote,
                    description=desc,
                    url=item.get("hostedUrl") or "",
                )
            )
        if not jobs:
            logger.warning("Lever %s returned 0 jobs; skipping", self.company)
        return FetchResult(jobs=jobs, ok=True)


class RemotiveSource(JobSource):
    """Adapter for Remotive public remote-jobs API."""

    def __init__(self, limit: int = 150, timeout: float = 20.0):
        self.limit = limit
        self.source_name = "remotive"
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        url = "https://remotive.com/api/remote-jobs?category=software-dev"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Remotive returned status %s", resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
        except Exception as exc:
            logger.warning("Remotive fetch failed: %s", exc)
            return FetchResult(jobs=[], ok=False)

        jobs: list[RawJob] = []
        for item in (data.get("jobs") or [])[: self.limit]:
            desc = clean_html(item.get("description"))
            title = (item.get("title") or "").strip()
            if not title or not desc:
                continue
            loc = item.get("candidate_required_location") or "Remote"
            jobs.append(
                RawJob(
                    source=self.source_name,
                    external_id=str(item.get("id")),
                    title=title,
                    company=(item.get("company_name") or "Unknown").strip(),
                    location=loc,
                    remote=True,
                    description=desc,
                    url=item.get("url") or "",
                )
            )
        if not jobs:
            logger.warning("Remotive returned 0 jobs; skipping")
        return FetchResult(jobs=jobs, ok=True)


def build_default_sources() -> list[JobSource]:
    settings = get_settings()
    gh_slugs = list(dict.fromkeys([*GREENHOUSE_COMPANIES, *settings.extra_greenhouse_companies]))
    lv_slugs = list(dict.fromkeys([*LEVER_COMPANIES, *settings.extra_lever_companies]))
    sources: list[JobSource] = [GreenhouseSource(c) for c in gh_slugs]
    sources.extend(LeverSource(c) for c in lv_slugs)
    sources.append(RemotiveSource(limit=150))
    return sources
