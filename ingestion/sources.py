"""Public job-board source adapters (Greenhouse, Lever, Ashby, SmartRecruiters, Remotive, Adzuna)."""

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
    "groww",
    "slice",
    "druva",
    "commerceiq",
    "rubrik",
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
    "paytm",
    "meesho",
    "cred",
    "palantir",
    "zoox",
]

ASHBY_COMPANIES: list[str] = [
    "sarvam",
    "atlan",
    "drata",
    "modal",
    "linear",
    "supabase",
    "cohere",
    "perplexity",
    "replit",
]

SMARTRECRUITERS_COMPANIES: list[str] = [
    "swiggy",
    "freshworks",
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


class AshbySource(JobSource):
    """Adapter for Ashby public job board JSON API."""

    def __init__(self, company: str, timeout: float = 12.0):
        self.company = company
        self.source_name = f"ashby:{company}"
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{self.company}"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Ashby %s returned status %s", self.company, resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
        except Exception as exc:
            logger.warning("Ashby %s fetch failed: %s", self.company, exc)
            return FetchResult(jobs=[], ok=False)

        jobs: list[RawJob] = []
        for item in data.get("jobs") or []:
            if item.get("isListed") is False:
                continue
            title = (item.get("title") or "").strip()
            desc = (item.get("descriptionPlain") or "").strip() or clean_html(item.get("descriptionHtml"))
            if not title or not desc:
                continue
            loc = (item.get("location") or "").strip()
            if not loc:
                postal = (item.get("address") or {}).get("postalAddress") or {}
                loc = ", ".join(
                    str(postal.get(k)).strip()
                    for k in ("addressLocality", "addressCountry")
                    if postal.get(k)
                ) or "Unspecified"
            workplace = str(item.get("workplaceType") or "").lower()
            is_remote = bool(item.get("isRemote")) or workplace == "remote" or "remote" in loc.lower()
            jobs.append(
                RawJob(
                    source=self.source_name,
                    external_id=str(item.get("id")),
                    title=title,
                    company=self.company.capitalize(),
                    location=loc,
                    remote=is_remote,
                    description=desc,
                    url=item.get("jobUrl") or item.get("applyUrl") or "",
                )
            )
        if not jobs:
            logger.warning("Ashby %s returned 0 jobs; skipping", self.company)
        return FetchResult(jobs=jobs, ok=True)


class SmartRecruitersSource(JobSource):
    """Adapter for SmartRecruiters public postings API."""

    def __init__(self, company: str, limit: int = 12, timeout: float = 12.0):
        self.company = company
        self.source_name = f"smartrecruiters:{company}"
        self.limit = limit
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        list_url = f"https://api.smartrecruiters.com/v1/companies/{self.company}/postings?limit={self.limit}"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(list_url)
                if resp.status_code != 200:
                    logger.warning("SmartRecruiters %s returned status %s", self.company, resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
                postings = data.get("content") or []
                jobs: list[RawJob] = []
                for item in postings[: self.limit]:
                    pid = str(item.get("id") or "")
                    title = (item.get("name") or "").strip()
                    if not pid or not title:
                        continue
                    loc_obj = item.get("location") or {}
                    loc = (
                        loc_obj.get("fullLocation")
                        or ", ".join(p for p in (loc_obj.get("city"), loc_obj.get("country")) if p)
                        or "Unspecified"
                    )
                    is_remote = bool(loc_obj.get("remote")) or "remote" in loc.lower()
                    company_name = ((item.get("company") or {}).get("name") or self.company).strip()

                    desc = ""
                    posting_url = f"https://jobs.smartrecruiters.com/{self.company}/{pid}"
                    try:
                        detail_resp = client.get(
                            f"https://api.smartrecruiters.com/v1/companies/{self.company}/postings/{pid}"
                        )
                        if detail_resp.status_code == 200:
                            detail = detail_resp.json()
                            posting_url = detail.get("postingUrl") or posting_url
                            sections = (detail.get("jobAd") or {}).get("sections") or {}
                            parts = [
                                clean_html((sections.get(sec) or {}).get("text"))
                                for sec in ("jobDescription", "qualifications", "additionalInformation")
                            ]
                            desc = " ".join(p for p in parts if p).strip()
                    except Exception as exc:
                        logger.warning("SmartRecruiters %s detail fetch failed for %s: %s", self.company, pid, exc)

                    if not desc:
                        meta = [
                            ((item.get(k) or {}).get("label") or "")
                            for k in ("department", "function", "experienceLevel", "typeOfEmployment")
                        ]
                        desc = " ".join(m for m in meta if m).strip() or f"{title} at {company_name} ({loc})"

                    jobs.append(
                        RawJob(
                            source=self.source_name,
                            external_id=pid,
                            title=title,
                            company=company_name.title() if company_name.isupper() else company_name,
                            location=loc,
                            remote=is_remote,
                            description=desc,
                            url=posting_url,
                        )
                    )
        except Exception as exc:
            logger.warning("SmartRecruiters %s fetch failed: %s", self.company, exc)
            return FetchResult(jobs=[], ok=False)

        if not jobs:
            logger.warning("SmartRecruiters %s returned 0 jobs; skipping", self.company)
        return FetchResult(jobs=jobs, ok=True)


class AdzunaSource(JobSource):
    """Adapter for Adzuna official Jobs Search API (supports India 'in' and global countries)."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        country: str = "in",
        what: str = "software engineer developer",
        results_per_page: int = 30,
        timeout: float = 15.0,
    ):
        self.app_id = app_id
        self.app_key = app_key
        self.country = country
        self.what = what
        self.results_per_page = results_per_page
        self.source_name = f"adzuna:{country}"
        self.timeout = timeout

    def fetch(self) -> FetchResult:
        url = f"https://api.adzuna.com/v1/api/jobs/{self.country}/search/1"
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": self.results_per_page,
            "what": self.what,
        }
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url, params=params)
                if resp.status_code != 200:
                    logger.warning("Adzuna %s returned status %s", self.country, resp.status_code)
                    return FetchResult(jobs=[], ok=False)
                data = resp.json()
        except Exception as exc:
            logger.warning("Adzuna %s fetch failed: %s", self.country, exc)
            return FetchResult(jobs=[], ok=False)

        jobs: list[RawJob] = []
        for item in data.get("results") or []:
            title = (item.get("title") or "").strip()
            desc = clean_html(item.get("description"))
            if not title or not desc:
                continue
            loc = ((item.get("location") or {}).get("display_name") or "").strip() or self.country.upper()
            company = ((item.get("company") or {}).get("display_name") or "Unknown").strip()
            s_min = item.get("salary_min")
            s_max = item.get("salary_max")
            is_remote = "remote" in f"{title} {loc}".lower()
            jobs.append(
                RawJob(
                    source=self.source_name,
                    external_id=str(item.get("id")),
                    title=title,
                    company=company,
                    location=loc,
                    remote=is_remote,
                    description=desc,
                    url=item.get("redirect_url") or "",
                    salary_min=int(s_min) if isinstance(s_min, (int, float)) else None,
                    salary_max=int(s_max) if isinstance(s_max, (int, float)) else None,
                )
            )
        if not jobs:
            logger.warning("Adzuna %s returned 0 jobs; skipping", self.country)
        return FetchResult(jobs=jobs, ok=True)


def build_default_sources() -> list[JobSource]:
    settings = get_settings()
    gh_slugs = list(dict.fromkeys([*GREENHOUSE_COMPANIES, *settings.extra_greenhouse_companies]))
    lv_slugs = list(dict.fromkeys([*LEVER_COMPANIES, *settings.extra_lever_companies]))
    ashby_slugs = list(dict.fromkeys([*ASHBY_COMPANIES, *settings.extra_ashby_companies]))
    sr_slugs = list(dict.fromkeys([*SMARTRECRUITERS_COMPANIES, *settings.extra_smartrecruiters_companies]))

    sources: list[JobSource] = [GreenhouseSource(c) for c in gh_slugs]
    sources.extend(LeverSource(c) for c in lv_slugs)
    sources.extend(AshbySource(c) for c in ashby_slugs)
    sources.extend(SmartRecruitersSource(c) for c in sr_slugs)
    sources.append(RemotiveSource(limit=150))
    if settings.adzuna_app_id and settings.adzuna_app_key:
        sources.append(
            AdzunaSource(
                app_id=settings.adzuna_app_id,
                app_key=settings.adzuna_app_key,
                country=settings.adzuna_country,
                what=settings.adzuna_query,
            )
        )
    return sources
