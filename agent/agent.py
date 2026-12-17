"""SkillSignal 4-tool agent loop with persistent user memory and groundedness enforcement."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.tools import TOOL_SCHEMAS, execute_tool
from app.config import get_settings
from app.limits import llm_budget, violation_counter
from app.llm import LLMBudgetExceededError, call_llm_with_tools
from app.models import Resume, UserMemory
from app.schemas import ChatMessage, ChatResponse, ToolCallTrace
from matching.rank import compute_skill_overlap

logger = logging.getLogger("skillsignal")

REMOVED_LINK_TEXT = "[link removed: not from search results]"
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_TITLE_AT_COMPANY_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]|\d+\.)\s*(?:\*\*)?([A-Za-z0-9][A-Za-z0-9\s/+\-\(\)&\.]{2,60}?)\s+at\s+([A-Z][A-Za-z0-9&\.\-\s]{1,40}?)(?:\*\*)?(?=\s*(?:\(|\[|—|-|:|\n|$))"
)


def load_user_memory(db: Session, user_id: int) -> dict[str, Any]:
    memory = db.execute(select(UserMemory).where(UserMemory.user_id == user_id)).scalar_one_or_none()
    if memory is None:
        return {}
    return dict(memory.preferences or {})


def _build_system_prompt(user_id: int, memory: dict[str, Any]) -> str:
    mem_text = json.dumps(memory) if memory else "{}"
    return (
        "You are SkillSignal, a career and job-matching assistant.\n"
        f"Saved user preferences (user_memory): {mem_text}\n"
        "Rules:\n"
        "1. Always apply saved user preferences (for example remote_only=true) when searching or matching jobs.\n"
        "2. When the user states a persistent preference (e.g. 'remote only' -> remote_only=true, "
        "'salary >= 120k' -> salary_min=120000, 'prefer NYC' -> preferred_location='NYC'), "
        "call save_preference(key, value) immediately.\n"
        "3. When the user asks about their own resume, skills, experience level, or background, call get_my_resume() "
        "and answer directly from it.\n"
        "4. For simple greetings or general help, reply directly without unnecessary job searches.\n"
        "5. match_resume() already returns matched_skills, missing_skills, and one_skill_away_jobs, so avoid calling skill_gap repeatedly; aim to finish within 2-3 tool calls.\n"
        "6. GROUNDEDNESS RULE: Every job you mention in your final answer MUST come directly from a tool result "
        "in this conversation, and MUST include its exact markdown link [Title at Company](url).\n"
        "7. Never invent job titles, companies, salaries, or URLs."
    )


def _extract_jobs_from_tool_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for key in ("jobs", "matches", "one_skill_away_jobs"):
        items = result.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "job_id" in item and "url" in item:
                    collected.append(item)
    if isinstance(result.get("job"), dict) and "job_id" in result["job"]:
        collected.append(result["job"])
    return collected


def _matches_tool_job_company(title: str, company: str, referenced_jobs: list[dict[str, Any]]) -> bool:
    t_norm = title.strip().lower()
    c_norm = company.strip().lower()
    for job in referenced_jobs:
        jt = str(job.get("title") or "").strip().lower()
        jc = str(job.get("company") or "").strip().lower()
        if not jt or not jc:
            continue
        if (t_norm == jt or t_norm in jt or jt in t_norm) and (c_norm == jc or c_norm in jc or jc in c_norm):
            return True
    return False


def enforce_groundedness(
    answer: str,
    referenced_jobs: list[dict[str, Any]],
) -> tuple[str, bool, int, list[str]]:
    """Strip ungrounded URLs and flag ungrounded job/company pairs against tool results."""
    allowed_urls = {str(j.get("url")).strip() for j in referenced_jobs if j.get("url")}
    violations: list[str] = []
    removed_links = 0

    def _replace_md(match: re.Match[str]) -> str:
        nonlocal removed_links
        label = match.group(1).strip()
        raw_url = match.group(2).strip()
        clean_url = raw_url.rstrip(".,;:")

        if " at " in label:
            t_part, c_part = label.rsplit(" at ", 1)
            if not _matches_tool_job_company(t_part, c_part, referenced_jobs):
                violations.append(f"ungrounded_job:{label}")

        if raw_url in allowed_urls or clean_url in allowed_urls:
            return match.group(0)

        removed_links += 1
        violations.append(f"ungrounded_url:{clean_url}")
        return f"{label} {REMOVED_LINK_TEXT}"

    sanitized = _MD_LINK_RE.sub(_replace_md, answer)

    def _replace_bare(match: re.Match[str]) -> str:
        nonlocal removed_links
        raw_url = match.group(0)
        clean_url = raw_url.rstrip(".,;:")
        if raw_url in allowed_urls or clean_url in allowed_urls:
            return raw_url
        removed_links += 1
        violations.append(f"ungrounded_url:{clean_url}")
        trailing = raw_url[len(clean_url) :]
        return f"{REMOVED_LINK_TEXT}{trailing}"

    # Inspect remaining URLs outside markdown links
    segments: list[str] = []
    last_idx = 0
    for md_match in _MD_LINK_RE.finditer(sanitized):
        segments.append(_BARE_URL_RE.sub(_replace_bare, sanitized[last_idx : md_match.start()]))
        segments.append(md_match.group(0))
        last_idx = md_match.end()
    segments.append(_BARE_URL_RE.sub(_replace_bare, sanitized[last_idx:]))
    sanitized = "".join(segments)

    # Check bulleted/numbered "Title at Company" mentions that didn't use a markdown link
    for m in _TITLE_AT_COMPANY_RE.finditer(sanitized):
        t_part, c_part = m.group(1).strip(), m.group(2).strip()
        if not _matches_tool_job_company(t_part, c_part, referenced_jobs):
            tag = f"ungrounded_job:{t_part} at {c_part}"
            if tag not in violations:
                violations.append(tag)

    grounded = len(violations) == 0
    if violations:
        total_today = violation_counter.record(len(violations))
        logger.warning(
            "Groundedness violations=%d utc_today_total=%d details=%s",
            len(violations),
            total_today,
            violations[:5],
        )

    return sanitized, grounded, removed_links, violations


def _build_chat_response(
    user_id: int,
    answer: str,
    traces: list[ToolCallTrace],
    referenced_jobs: list[dict[str, Any]],
    memory: dict[str, Any],
    limited_mode: bool = False,
) -> ChatResponse:
    sanitized, grounded, removed_links, violations = enforce_groundedness(answer, referenced_jobs)
    return ChatResponse(
        user_id=user_id,
        answer=sanitized,
        tool_calls=traces,
        referenced_jobs=referenced_jobs,
        memory=memory,
        limited_mode=limited_mode,
        grounded=grounded,
        removed_links=removed_links,
        violations=violations,
    )


def _deterministic_agent_turn(
    db: Session,
    user_id: int,
    message: str,
    memory: dict[str, Any],
    limited_mode: bool = False,
) -> ChatResponse:
    """Tool-calling fallback planner when LLM_PROVIDER=mock or no API key is configured."""
    lower = message.lower()
    traces: list[ToolCallTrace] = []
    referenced_by_id: dict[int, dict[str, Any]] = {}
    prefs = dict(memory)

    if any(phrase in lower for phrase in ("remote only", "only remote", "prefer remote")):
        res = execute_tool(db, "save_preference", {"key": "remote_only", "value": True}, user_id)
        prefs = res["preferences"]
        traces.append(ToolCallTrace(tool="save_preference", arguments={"key": "remote_only", "value": True}, result_summary=res["summary"]))

    sal_match = re.search(r"(?:min(?:imum)?\s*salary|at least|>=?)\s*\$?\s*(\d{2,3})\s*k", lower)
    if sal_match:
        sal_val = int(sal_match.group(1)) * 1000
        res = execute_tool(db, "save_preference", {"key": "salary_min", "value": sal_val}, user_id)
        prefs = res["preferences"]
        traces.append(ToolCallTrace(tool="save_preference", arguments={"key": "salary_min", "value": sal_val}, result_summary=res["summary"]))

    remote_filter: bool | None = True if (prefs.get("remote_only") or "remote" in lower) else None
    salary_filter: int | None = int(prefs["salary_min"]) if "salary_min" in prefs else None
    india_or_remote_filter = any(w in lower for w in ("india", "bengaluru", "bangalore", "pune", "hyderabad", "mumbai", "delhi", "noida", "gurugram", "chennai"))
    fresher_filter = "intern,junior,mid" if any(w in lower for w in ("fresher", "intern", "junior", "entry level", "entry-level", "new grad")) else None

    stripped_lower = lower.strip(" ?!.")
    if stripped_lower in {"hi", "hello", "hey", "help", "what can you do"}:
        return _build_chat_response(
            user_id,
            "Hi! I can summarize your uploaded resume, match you against live jobs, find roles where you are one skill away, check skill gaps (`skill gap job #id`), and remember preferences like `remote only`.",
            traces,
            [],
            prefs,
            limited_mode,
        )

    wants_resume_info = any(
        phrase in lower
        for phrase in (
            "experience level",
            "what skills do i have",
            "my skills",
            "summarize my resume",
            "summary of my resume",
            "about my resume",
            "what is in my resume",
            "read my resume",
            "my background",
        )
    ) and not any(k in lower for k in ("job", "jobs", "role", "roles", "match", "one skill away", "1 skill away"))
    if wants_resume_info:
        r_res = execute_tool(db, "get_my_resume", {}, user_id)
        traces.append(ToolCallTrace(tool="get_my_resume", arguments={}, result_summary="loaded" if "parsed" in r_res else "missing"))
        if "error" in r_res:
            return _build_chat_response(user_id, r_res["error"], traces, [], prefs, limited_mode)
        p = r_res["parsed"]
        ans = (
            f"From your resume: **Roles:** {', '.join(p.get('roles') or []) or 'unspecified'} | "
            f"**Experience:** {p.get('years_experience', 0)} yrs | "
            f"**Skills:** {', '.join(p.get('skills') or []) or 'none detected'} | "
            f"**Preferred locations:** {', '.join(p.get('preferred_locations') or []) or 'unspecified'}."
        )
        return _build_chat_response(user_id, ans, traces, [], prefs, limited_mode)

    job_id_match = re.search(r"job\s*#?\s*(\d+)", lower)
    if "skill gap" in lower and job_id_match:
        jid = int(job_id_match.group(1))
        gap_res = execute_tool(db, "skill_gap", {"job_id": jid}, user_id)
        traces.append(ToolCallTrace(tool="skill_gap", arguments={"job_id": jid}, result_summary=f"missing={gap_res.get('missing_skills', [])}"))
        for item in _extract_jobs_from_tool_result(gap_res):
            referenced_by_id[int(item["job_id"])] = item
        if "error" in gap_res:
            return _build_chat_response(user_id, gap_res["error"], traces, [], prefs, limited_mode)
        j = gap_res["job"]
        ans = (
            f"Skill gap for [{j['title']} at {j['company']}]({j['url']}): "
            f"matched `{', '.join(gap_res['matched_skills']) or 'none'}`, "
            f"missing `{', '.join(gap_res['missing_skills']) or 'none'}` "
            f"(overlap {gap_res['overlap_score']:.0%})."
        )
        return _build_chat_response(user_id, ans, traces, list(referenced_by_id.values()), prefs, limited_mode)

    wants_one_skill = "one skill away" in lower or "1 skill away" in lower or "missing one skill" in lower
    wants_resume_match = any(k in lower for k in ("resume", "match me", "for me", "my skills")) or wants_one_skill

    resume = db.execute(
        select(Resume).where(Resume.user_id == user_id).order_by(Resume.id.desc()).limit(1)
    ).scalar_one_or_none()

    lines: list[str] = []
    if prefs.get("remote_only"):
        lines.append("Applying your saved preference: **remote only**.")

    if wants_resume_match and resume is not None:
        match_args: dict[str, Any] = {}
        if remote_filter is not None:
            match_args["remote"] = remote_filter
        if salary_filter is not None:
            match_args["salary_min"] = salary_filter
        if india_or_remote_filter:
            match_args["india_or_remote"] = True
        if fresher_filter:
            match_args["seniorities"] = fresher_filter

        m_res = execute_tool(db, "match_resume", match_args, user_id)
        traces.append(
            ToolCallTrace(
                tool="match_resume",
                arguments=match_args,
                result_summary=f"matches={len(m_res.get('matches', []))}, one_skill_away={len(m_res.get('one_skill_away_jobs', []))}",
            )
        )
        for item in _extract_jobs_from_tool_result(m_res):
            referenced_by_id[int(item["job_id"])] = item

        query_terms = [w for w in ("python", "sql", "fastapi", "react", "pytorch", "kubernetes", "aws", "ml", "data", "backend", "frontend", "devops") if w in lower]
        if query_terms:
            search_args = {"query": " ".join(query_terms), "filters": {k: v for k, v in {"remote": remote_filter, "salary_min": salary_filter}.items() if v is not None}}
            s_res = execute_tool(db, "search_jobs", search_args, user_id)
            traces.append(ToolCallTrace(tool="search_jobs", arguments=search_args, result_summary=f"count={s_res.get('count', 0)}"))
            r_skills = list((resume.parsed or {}).get("skills") or [])
            candidates_for_osa: list[dict[str, Any]] = []
            for j in s_res.get("jobs", []):
                _, matched, missing = compute_skill_overlap(r_skills, j.get("skills", []))
                enriched = {**j, "matched_skills": matched, "missing_skills": missing, "one_skill_away": missing[0] if len(missing) == 1 else None}
                referenced_by_id[int(j["job_id"])] = enriched
                candidates_for_osa.append(enriched)

            if wants_one_skill:
                osa = [c for c in candidates_for_osa if c.get("one_skill_away")]
                if not osa:
                    osa = m_res.get("one_skill_away_jobs", [])
                if osa:
                    lines.append("Here are roles where you are **one skill away**:")
                    for j in osa[:5]:
                        lines.append(f"- [{j['title']} at {j['company']}]({j['url']}) — missing only `{j['one_skill_away']}`")
                    return _build_chat_response(user_id, "\n".join(lines), traces, list(referenced_by_id.values()), prefs, limited_mode)

        target_list = m_res.get("one_skill_away_jobs", []) if wants_one_skill else m_res.get("matches", [])
        if target_list:
            heading = "Roles where you are **one skill away**:" if wants_one_skill else "Top matched roles for your resume:"
            lines.append(heading)
            for j in target_list[:5]:
                extra = f" — missing `{j['one_skill_away']}`" if j.get("one_skill_away") else f" — score `{j.get('final_score', 0):.2f}`"
                lines.append(f"- [{j['title']} at {j['company']}]({j['url']}){extra}")
        else:
            lines.append("No matching jobs found with those exact constraints.")
        return _build_chat_response(user_id, "\n".join(lines), traces, list(referenced_by_id.values()), prefs, limited_mode)

    filters_dict: dict[str, Any] = {}
    if remote_filter is not None:
        filters_dict["remote"] = remote_filter
    if salary_filter is not None:
        filters_dict["salary_min"] = salary_filter

    s_args = {"query": message, "filters": filters_dict}
    s_res = execute_tool(db, "search_jobs", s_args, user_id)
    traces.append(ToolCallTrace(tool="search_jobs", arguments=s_args, result_summary=f"count={s_res.get('count', 0)}"))
    for item in _extract_jobs_from_tool_result(s_res):
        referenced_by_id[int(item["job_id"])] = item

    jobs = s_res.get("jobs", [])
    if jobs:
        lines.append("Here are the top matching jobs from the live index:")
        for j in jobs[:5]:
            loc = "Remote" if j.get("remote") else (j.get("location") or "Unspecified")
            lines.append(f"- [{j['title']} at {j['company']}]({j['url']}) ({loc})")
    else:
        if traces and traces[0].tool == "save_preference":
            lines.append("Saved your preference.")
        else:
            lines.append("I searched the job index and found no active jobs matching your criteria.")

    return _build_chat_response(
        user_id=user_id,
        answer="\n".join(lines),
        traces=traces,
        referenced_jobs=list(referenced_by_id.values()),
        memory=prefs,
        limited_mode=limited_mode,
    )


def run_agent_chat(
    db: Session,
    user_id: int,
    message: str,
    history: list[ChatMessage] | None = None,
    max_steps: int = 8,
) -> ChatResponse:
    """Run the SkillSignal agent tool-calling loop (up to 5 steps) with user_memory."""
    settings = get_settings()
    memory = load_user_memory(db, user_id)

    if llm_budget.is_exhausted(settings.max_llm_calls_per_day):
        return _deterministic_agent_turn(
            db=db, user_id=user_id, message=message, memory=memory, limited_mode=True
        )

    if settings.llm_provider == "mock" or not settings.llm_api_key:
        return _deterministic_agent_turn(db=db, user_id=user_id, message=message, memory=memory)

    system_prompt = _build_system_prompt(user_id, memory)
    capped_history = (history or [])[-10:]
    messages: list[dict[str, Any]] = [
        {"role": m.role, "content": m.content} for m in capped_history
    ]
    messages.append({"role": "user", "content": message})

    traces: list[ToolCallTrace] = []
    referenced_by_id: dict[int, dict[str, Any]] = {}
    final_answer = ""

    for _ in range(max_steps):
        try:
            resp = call_llm_with_tools(messages=messages, tools=TOOL_SCHEMAS, system_prompt=system_prompt)
        except LLMBudgetExceededError:
            return _deterministic_agent_turn(
                db=db, user_id=user_id, message=message, memory=memory, limited_mode=True
            )
        except Exception as exc:
            logger.warning("LLM tool-calling failed (%s); falling back to deterministic planner", type(exc).__name__)
            return _deterministic_agent_turn(
                db=db, user_id=user_id, message=message, memory=memory, limited_mode=True
            )
        if not resp.tool_calls:
            final_answer = resp.content.strip()
            break

        if settings.llm_provider == "anthropic":
            assistant_blocks: list[dict[str, Any]] = []
            if resp.content:
                assistant_blocks.append({"type": "text", "text": resp.content})
            for tc in resp.tool_calls:
                assistant_blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
            messages.append({"role": "assistant", "content": assistant_blocks})

            tool_results_blocks: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                result = execute_tool(db, tc.name, tc.arguments, default_user_id=user_id)
                for item in _extract_jobs_from_tool_result(result):
                    referenced_by_id[int(item["job_id"])] = item
                traces.append(
                    ToolCallTrace(
                        tool=tc.name,
                        arguments=tc.arguments,
                        result_summary=json.dumps(result)[:200],
                    )
                )
                tool_results_blocks.append(
                    {"type": "tool_result", "tool_use_id": tc.id, "content": json.dumps(result)}
                )
            messages.append({"role": "user", "content": tool_results_blocks})
        else:
            assistant_tool_calls: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                tc_payload: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                if tc.extra_content is not None:
                    tc_payload["extra_content"] = tc.extra_content
                assistant_tool_calls.append(tc_payload)
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or None,
                    "tool_calls": assistant_tool_calls,
                }
            )
            for tc in resp.tool_calls:
                result = execute_tool(db, tc.name, tc.arguments, default_user_id=user_id)
                for item in _extract_jobs_from_tool_result(result):
                    referenced_by_id[int(item["job_id"])] = item
                traces.append(
                    ToolCallTrace(
                        tool=tc.name,
                        arguments=tc.arguments,
                        result_summary=json.dumps(result)[:200],
                    )
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
                )
    else:
        final_answer = "Reached the maximum tool-calling steps; please refine your query."

    updated_memory = load_user_memory(db, user_id)
    return _build_chat_response(
        user_id=user_id,
        answer=final_answer,
        traces=traces,
        referenced_jobs=list(referenced_by_id.values()),
        memory=updated_memory,
    )
