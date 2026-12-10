"""LLM client with structured outputs (with retry), tool calling, and offline fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.limits import llm_budget
from app.schemas import JobParsed, ResumeParsed
from app.skills import ALIASES, normalize_skill


class LLMBudgetExceededError(RuntimeError):
    """Raised when the global daily LLM call budget is exhausted."""

T = TypeVar("T", bound=BaseModel)

KNOWN_SKILLS = [
    "python", "sql", "postgresql", "postgres", "pgvector", "fastapi", "django", "flask",
    "docker", "kubernetes", "aws", "gcp", "azure", "terraform", "linux", "git",
    "typescript", "javascript", "react", "next.js", "node.js", "graphql", "rest",
    "go", "golang", "rust", "java", "c++", "scala", "spark", "airflow", "kafka",
    "dbt", "snowflake", "bigquery", "pandas", "numpy", "scikit-learn", "pytorch",
    "tensorflow", "langchain", "llm", "rag", "openai", "anthropic", "redis",
    "elasticsearch", "prometheus", "grafana", "ci/cd", "github actions", "mlops",
    "machine learning", "deep learning", "nlp", "computer vision", "data engineering",
    "microservices", "grpc", "celery", "pydantic", "sqlalchemy", "streamlit", "html", "css",
]


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMToolResponse:
    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


def extract_skills_from_text(text: str) -> list[str]:
    """Deterministic skill extractor used as offline/fallback parser."""
    lowered = f" {text.lower()} "
    found: list[str] = []
    candidates = list(dict.fromkeys([*KNOWN_SKILLS, *ALIASES.keys()]))
    for skill in candidates:
        escaped = re.escape(skill)
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, lowered):
            normalized = normalize_skill(skill)
            if normalized and normalized not in found:
                found.append(normalized)
    return found[:25]


def _extract_salary_range(text: str) -> tuple[int | None, int | None]:
    matches = re.findall(r"\$\s?(\d{2,3})[,\s]?(\d{3})?", text)
    values: list[int] = []
    for thousands, hundreds in matches:
        num = int(thousands) * 1000 + (int(hundreds) if hundreds else 0)
        if 30_000 <= num <= 900_000:
            values.append(num)
    if not values:
        k_matches = re.findall(r"\$\s?(\d{2,3})\s?[kK]\b", text)
        values = [int(k) * 1000 for k in k_matches if 30 <= int(k) <= 900]
    if not values:
        return None, None
    values.sort()
    return values[0], values[-1] if len(values) > 1 else values[0]


def _infer_seniority(title: str, text: str) -> str:
    combined = f"{title} {text[:400]}".lower()
    if any(w in combined for w in ("intern", "internship")):
        return "intern"
    if any(w in combined for w in ("staff", "principal")):
        return "staff"
    if any(w in combined for w in ("lead", "manager", "head of")):
        return "lead"
    if any(w in combined for w in ("senior", "sr.", "sr ")):
        return "senior"
    if any(w in combined for w in ("junior", "jr.", "jr ", "entry", "fresher", "new grad", "associate")):
        return "junior"
    return "mid"


def heuristic_parse_job(title: str, description: str, location: str = "Unspecified", remote: bool = False) -> JobParsed:
    """Parse a job description into JobParsed without an LLM call."""
    salary_min, salary_max = _extract_salary_range(description)
    is_remote = remote or bool(re.search(r"\b(remote|work from home|wfh|distributed)\b", f"{location} {description[:600]}", re.I))
    return JobParsed(
        title=title.strip() or "Software Engineer",
        skills=extract_skills_from_text(f"{title}\n{description}"),
        seniority=_infer_seniority(title, description),
        salary_min=salary_min,
        salary_max=salary_max,
        location=location or ("Remote" if is_remote else "Unspecified"),
        remote=is_remote,
    )


def heuristic_parse_resume(raw_text: str) -> ResumeParsed:
    """Parse a resume into ResumeParsed without an LLM call."""
    skills = extract_skills_from_text(raw_text)
    years_match = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", raw_text, re.I)
    years = float(years_match.group(1)) if years_match else (0.5 if "intern" in raw_text.lower() else 1.0)

    roles: list[str] = []
    role_candidates = [
        "Backend Engineer", "Software Engineer", "Data Engineer", "Data Scientist",
        "ML Engineer", "Machine Learning Engineer", "Frontend Engineer",
        "Full Stack Engineer", "DevOps Engineer", "Site Reliability Engineer",
    ]
    lowered = raw_text.lower()
    for role in role_candidates:
        if role.lower() in lowered:
            roles.append(role)
    if not roles:
        if any(s in skills for s in ("pytorch", "tensorflow", "scikit-learn", "machine learning")):
            roles.append("ML Engineer")
        elif any(s in skills for s in ("react", "typescript", "javascript", "css")):
            roles.append("Frontend Engineer")
        elif any(s in skills for s in ("kubernetes", "terraform", "docker", "aws")):
            roles.append("DevOps Engineer")
        else:
            roles.append("Backend Engineer")

    preferred_locations: list[str] = []
    if "remote" in lowered:
        preferred_locations.append("Remote")
    for city in ["San Francisco", "New York", "Seattle", "Austin", "Bengaluru", "Bangalore", "London", "Toronto"]:
        if city.lower() in lowered:
            preferred_locations.append(city)
    if not preferred_locations:
        preferred_locations.append("Remote")

    return ResumeParsed(
        skills=skills,
        years_experience=years,
        roles=roles[:5],
        preferred_locations=preferred_locations[:5],
    )


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


_UNSUPPORTED_RESPONSE_FORMAT: set[tuple[str, str]] = set()


def _is_unsupported_param_error(exc: Exception, param_name: str) -> bool:
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    if param_name in msg:
        return True
    return status in (400, 422) and ("not supported" in msg or "unsupported" in msg or "unknown" in msg)


def _call_openai_json(
    prompt: str,
    system_prompt: str,
    schema: dict[str, Any],
    api_key: str,
    model: str,
    base_url: str | None = None,
) -> str:
    from openai import OpenAI

    resolved_base = base_url if base_url is not None else (get_settings().llm_base_url or None)
    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if resolved_base:
        client_kwargs["base_url"] = resolved_base
    client = OpenAI(**client_kwargs)
    cache_key = (resolved_base or "", model)

    if cache_key not in _UNSUPPORTED_RESPONSE_FORMAT:
        messages = [
            {
                "role": "system",
                "content": f"{system_prompt}\nReturn ONLY valid JSON matching this schema:\n{json.dumps(schema)}",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            return response.choices[0].message.content or "{}"
        except Exception as exc:
            if not _is_unsupported_param_error(exc, "response_format"):
                raise
            _UNSUPPORTED_RESPONSE_FORMAT.add(cache_key)

    fallback_messages = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\nRespond with raw JSON ONLY (no markdown fences or extra prose) "
                f"matching this schema:\n{json.dumps(schema)}"
            ),
        },
        {"role": "user", "content": prompt},
    ]
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=fallback_messages,
    )
    return response.choices[0].message.content or "{}"


def _call_anthropic_json(prompt: str, system_prompt: str, schema: dict[str, Any], api_key: str, model: str) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=0,
        system=f"{system_prompt}\nReturn ONLY valid JSON matching this schema:\n{json.dumps(schema)}",
        messages=[{"role": "user", "content": prompt}],
    )
    text_blocks = [b.text for b in response.content if getattr(b, "type", "") == "text"]
    return "\n".join(text_blocks) or "{}"


def _fallback_parse(prompt: str, schema_cls: type[T], fallback_data: dict[str, Any] | None) -> T:
    if schema_cls is JobParsed:
        meta = fallback_data or {}
        return schema_cls.model_validate(
            heuristic_parse_job(
                title=meta.get("title", "Software Engineer"),
                description=prompt,
                location=meta.get("location", "Unspecified"),
                remote=bool(meta.get("remote", False)),
            ).model_dump()
        )
    if schema_cls is ResumeParsed:
        return schema_cls.model_validate(heuristic_parse_resume(prompt).model_dump())
    raise RuntimeError("No LLM API key configured for arbitrary schema parsing.")


def parse_structured(
    prompt: str,
    schema_cls: type[T],
    system_prompt: str = "Extract accurate structured fields from the text.",
    max_retries: int = 2,
    fallback_data: dict[str, Any] | None = None,
) -> T:
    """Call the configured LLM with a JSON schema, validate with Pydantic, and retry twice on failure."""
    settings = get_settings()

    if settings.llm_provider == "mock" or not settings.llm_api_key:
        return _fallback_parse(prompt, schema_cls, fallback_data)

    schema = schema_cls.model_json_schema()
    last_error: Exception | None = None
    current_prompt = prompt

    for attempt in range(max_retries + 1):
        if not llm_budget.consume(settings.max_llm_calls_per_day):
            return _fallback_parse(prompt, schema_cls, fallback_data)
        try:
            if settings.llm_provider == "anthropic":
                raw = _call_anthropic_json(current_prompt, system_prompt, schema, settings.llm_api_key, settings.llm_model)
            else:
                raw = _call_openai_json(current_prompt, system_prompt, schema, settings.llm_api_key, settings.llm_model)
            cleaned = _strip_json_fences(raw)
            return schema_cls.model_validate_json(cleaned)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            current_prompt = (
                f"{prompt}\n\nPrevious output failed validation with error: {exc}. "
                f"Fix the JSON to strictly match the schema."
            )

    raise ValueError(f"Structured output failed after {max_retries + 1} attempts: {last_error}")


def call_llm_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    system_prompt: str,
) -> LLMToolResponse:
    """Execute one turn of LLM chat completion with tool schemas."""
    settings = get_settings()

    if settings.llm_provider == "mock" or not settings.llm_api_key:
        raise RuntimeError("Mock/no-key mode handled by agent deterministic planner.")
    if not llm_budget.consume(settings.max_llm_calls_per_day):
        raise LLMBudgetExceededError("Daily LLM call budget exhausted.")

    if settings.llm_provider == "anthropic":
        from anthropic import Anthropic

        client = Anthropic(api_key=settings.llm_api_key)
        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]
        response = client.messages.create(
            model=settings.llm_model,
            max_tokens=1500,
            system=system_prompt,
            tools=anthropic_tools,
            messages=messages,
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for block in response.content:
            btype = getattr(block, "type", "")
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCallRequest(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input or {}),
                    )
                )
        return LLMToolResponse(content="\n".join(text_parts), tool_calls=tool_calls)

    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": settings.llm_api_key}
    if settings.llm_base_url:
        client_kwargs["base_url"] = settings.llm_base_url
    client = OpenAI(**client_kwargs)
    full_messages = [{"role": "system", "content": system_prompt}, *messages]
    try:
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=full_messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.2,
        )
    except Exception as exc:
        if not (_is_unsupported_param_error(exc, "tools") or _is_unsupported_param_error(exc, "tool_choice")):
            raise
        tool_guide = json.dumps(
            [{"name": t["function"]["name"], "parameters": t["function"]["parameters"]} for t in tools]
        )
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\nAvailable tools: {tool_guide}\n"
                    'To call a tool, respond ONLY with JSON: {"tool_call": {"name": "...", "arguments": {...}}}. '
                    "Otherwise respond normally with your final answer."
                ),
            },
            *messages,
        ]
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=prompt_messages,
            temperature=0.2,
        )
        raw_content = (response.choices[0].message.content or "").strip()
        try:
            payload = json.loads(_strip_json_fences(raw_content))
            if isinstance(payload, dict) and isinstance(payload.get("tool_call"), dict):
                tc_obj = payload["tool_call"]
                return LLMToolResponse(
                    content="",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_fallback_1",
                            name=str(tc_obj.get("name", "")),
                            arguments=dict(tc_obj.get("arguments") or {}),
                        )
                    ],
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        return LLMToolResponse(content=raw_content, tool_calls=[])

    msg = response.choices[0].message
    parsed_calls: list[ToolCallRequest] = []
    for tc in msg.tool_calls or []:
        raw_args = tc.function.arguments
        args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
        parsed_calls.append(ToolCallRequest(id=tc.id, name=tc.function.name, arguments=args))
    return LLMToolResponse(content=msg.content or "", tool_calls=parsed_calls)
