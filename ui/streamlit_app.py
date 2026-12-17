"""Streamlit UI for SkillSignal: Resume upload, ranked matches with feedback, and agent chat."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from ui.api_client import resolve_api_base_url, send_with_wakeup_retry

API_BASE_URL = resolve_api_base_url(getattr(st, "secrets", None))

st.set_page_config(page_title="SkillSignal", page_icon="🎯", layout="wide")


def api_request(
    method: str,
    path: str,
    ignore_404: bool = False,
    timeout: float = 30.0,
    **kwargs: Any,
) -> dict[str, Any] | None:
    url = f"{st.session_state.get('api_url', API_BASE_URL).rstrip('/')}{path}"
    spinner_ctx: dict[str, Any] = {"holder": None}

    def _on_retry(_attempt: int, _max_attempts: int) -> None:
        if spinner_ctx["holder"] is None:
            spinner_ctx["holder"] = st.spinner("Waking up the server, this can take up to a minute...")
            spinner_ctx["holder"].__enter__()

    try:
        return send_with_wakeup_retry(
            method=method,
            url=url,
            ignore_404=ignore_404,
            timeout=timeout,
            on_retry=_on_retry,
            **kwargs,
        )
    except Exception as exc:
        st.error(f"API error ({method} {path}): {exc}")
        return None
    finally:
        if spinner_ctx["holder"] is not None:
            spinner_ctx["holder"].__exit__(None, None, None)


def ensure_guest_session() -> dict[str, str]:
    """Ensure the Streamlit session holds a guest bearer token from POST /auth/guest."""
    token = st.session_state.get("access_token")
    if not token:
        auth = api_request("POST", "/auth/guest", json={"name": "streamlit-guest"})
        if auth and auth.get("access_token"):
            token = str(auth["access_token"])
            st.session_state["access_token"] = token
            st.session_state["user_id"] = auth.get("user_id")
    return {"Authorization": f"Bearer {token}"} if token else {}


if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "api_url" not in st.session_state:
    st.session_state["api_url"] = API_BASE_URL

with st.sidebar:
    st.title("SkillSignal")
    st.caption("Hybrid job search + personalised ranking + 4-tool agent")
    st.session_state["api_url"] = st.text_input("FastAPI URL", value=st.session_state["api_url"])
    auth_headers = ensure_guest_session()
    if st.session_state.get("user_id"):
        st.caption(f"Authenticated guest session (user #{st.session_state['user_id']})")
    if st.button("New Guest Session"):
        for k in ("access_token", "user_id", "parsed_resume", "latest_matches", "chat_history", "exported_data", "confirm_delete"):
            st.session_state.pop(k, None)
        ensure_guest_session()
        st.rerun()

    if st.button("Check API Health"):
        health = api_request("GET", "/health")
        if health:
            st.success(f"Backend: {health.get('status')}")

    admin_key_input = st.text_input("Admin Key (for ingestion)", type="password", value="")
    if st.button("Run Job Ingestion"):
        with st.spinner("Fetching & indexing jobs from Greenhouse, Lever, Remotive..."):
            ing = api_request(
                "POST",
                "/ingest",
                timeout=180.0,
                max_attempts=1,
                headers={"X-Admin-Key": admin_key_input} if admin_key_input else {},
                json={"max_llm_parse": 0, "use_llm": False},
            )
            if ing:
                st.success(
                    f"Fetched {ing['fetched']} | Inserted {ing['inserted']} | "
                    f"Updated {ing['updated']} | Skipped {ing['skipped_unchanged']}"
                )
                st.session_state.pop("latest_matches", None)

    st.divider()
    st.subheader("Your Data & Privacy")
    if st.button("Download my data"):
        exported = api_request(
            "GET",
            "/me/export",
            headers=auth_headers,
        )
        if exported is not None:
            st.session_state["exported_data"] = json.dumps(exported, indent=2)

    if "exported_data" in st.session_state:
        st.download_button(
            "Save JSON export",
            data=st.session_state["exported_data"],
            file_name=f"skillsignal_user_{st.session_state.get('user_id', 'me')}.json",
            mime="application/json",
        )

    if st.button("Delete my data"):
        st.session_state["confirm_delete"] = True

    if st.session_state.get("confirm_delete"):
        st.warning("This permanently deletes your user profile, resumes, feedback, and memory.")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Confirm delete", type="primary"):
            deleted = api_request(
                "DELETE",
                "/me",
                headers=auth_headers,
            )
            if deleted:
                for k in ("access_token", "user_id", "parsed_resume", "latest_matches", "chat_history", "exported_data", "confirm_delete"):
                    st.session_state.pop(k, None)
                st.success("Your data has been deleted.")
        if c_no.button("Cancel"):
            st.session_state.pop("confirm_delete", None)
            st.rerun()

    privacy_path = Path(__file__).resolve().parent.parent / "PRIVACY.md"
    st.markdown("[Privacy Policy (PRIVACY.md)](https://github.com/abhijitkk358/SkillSignal/blob/main/PRIVACY.md)")
    if privacy_path.exists():
        with st.expander("Read Privacy Notice"):
            st.markdown(privacy_path.read_text(encoding="utf-8"))

st.title("SkillSignal: Job-Matching Agent")

col_left, col_right = st.columns([1.15, 1.0], gap="large")

with col_left:
    st.subheader("1. Upload Resume")
    SAMPLE_FRESHER_RESUME = (
        "Computer Science graduate (2026) from Bengaluru seeking Backend / Python / Full-Stack "
        "fresher or intern roles. Built FastAPI REST APIs with PostgreSQL, SQL, Docker, Git, and "
        "Python; familiar with React and AWS."
    )
    uploaded_file = st.file_uploader("Upload PDF or TXT resume", type=["pdf", "txt"])
    pasted_text = st.text_area(
        "Or paste resume text",
        height=130,
        placeholder="Backend engineer with Python, FastAPI, PostgreSQL, Docker, AWS...",
    )
    btn_save, btn_demo = st.columns(2)
    if btn_save.button("Parse & Save Resume", type="primary"):
        data: dict[str, str] = {}
        files = None
        should_send = False
        if uploaded_file is not None:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")}
            should_send = True
        elif pasted_text.strip():
            data["raw_text"] = pasted_text.strip()
            should_send = True
        else:
            st.warning("Upload a file or paste resume text first.")

        if should_send:
            res = api_request("POST", "/resume", timeout=60.0, headers=auth_headers, data=data, files=files)
            if res:
                st.session_state["parsed_resume"] = res["parsed"]
                st.session_state.pop("latest_matches", None)
                st.success(f"Resume saved (resume_id={res['resume_id']})")

    if btn_demo.button("Try with a sample resume"):
        res = api_request(
            "POST",
            "/resume",
            timeout=60.0,
            headers=auth_headers,
            data={"raw_text": SAMPLE_FRESHER_RESUME},
        )
        if res:
            st.session_state["parsed_resume"] = res["parsed"]
            st.session_state.pop("latest_matches", None)
            st.success("Loaded sample fresher resume.")
            st.rerun()

    if "parsed_resume" in st.session_state:
        parsed = st.session_state["parsed_resume"]
        st.info(
            f"**Skills:** {', '.join(parsed.get('skills', [])) or 'none'}  \n"
            f"**Roles:** {', '.join(parsed.get('roles', [])) or 'none'}  \n"
            f"**Experience:** {parsed.get('years_experience', 0)} yrs | "
            f"**Locations:** {', '.join(parsed.get('preferred_locations', []))}"
        )

    st.divider()
    st.subheader("2. Ranked Matches & One-Skill-Away")
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        remote_opt = st.selectbox("Remote", ["Any", "Remote Only", "On-site Only"])
    with fcol2:
        location_filter = st.text_input("Location contains", value="")
    with fcol3:
        salary_floor = st.number_input(
            "Min Salary (Annual)",
            min_value=0,
            value=0,
            step=50000,
            help="Minimum annual salary in posting currency (e.g. INR for India roles, USD for US/Remote).",
        )

    tcol1, tcol2 = st.columns(2)
    with tcol1:
        india_or_remote = st.checkbox("India or Remote", value=True)
    with tcol2:
        include_senior = st.checkbox("Include senior roles", value=False)

    params: dict[str, Any] = {"limit": 10, "india_or_remote": india_or_remote}
    if not include_senior:
        params["seniorities"] = "intern,junior,mid"
    if remote_opt == "Remote Only":
        params["remote"] = True
    elif remote_opt == "On-site Only":
        params["remote"] = False
    if location_filter.strip():
        params["location"] = location_filter.strip()
    if salary_floor > 0:
        params["salary_min"] = int(salary_floor)

    if auth_headers and (
        st.button("Refresh Matches")
        or st.session_state.get("latest_matches_params") != params
        or "latest_matches" not in st.session_state
    ):
        match_res = api_request("GET", "/match", ignore_404=True, headers=auth_headers, params=params)
        if match_res is not None:
            st.session_state["latest_matches"] = match_res
            st.session_state["latest_matches_params"] = params

    latest = st.session_state.get("latest_matches")
    if latest and latest.get("_not_found"):
        st.info("Upload a resume in Section 1 or click 'Try with a sample resume' to view matches.")
    elif latest:
        top_learn = latest.get("top_skills_to_learn", [])
        if top_learn:
            summary_items = ", ".join(f"**{item['skill']}** ({item['count']} jobs)" for item in top_learn[:3])
            st.info(f"Top 3 skills to learn for these results: {summary_items}")
        matches = latest.get("matches", [])
        if not matches:
            st.caption("No matches yet. Try widening filters or running ingestion.")
        for item in matches:
            with st.container(border=True):
                top_a, top_b = st.columns([3.5, 1.5])
                with top_a:
                    st.markdown(f"**[{item['title']} — {item['company']}]({item['url']})**")
                    loc_str = "Remote" if item["remote"] else (item.get("location") or "Unspecified")
                    st.caption(
                        f"{loc_str} · {item.get('seniority') or 'mid'} · "
                        f"Final: `{item['final_score']:.3f}` "
                        f"(Search `{item['search_score']:.2f}`, Overlap `{item['skill_overlap']:.0%}`, "
                        f"Feedback `{item['feedback_boost']:+.2f}`)"
                    )
                    st.write(
                        f"**Why it matched:** Matched `{', '.join(item['matched_skills']) or 'none'}` | "
                        f"Missing `{', '.join(item['missing_skills']) or 'none'}`"
                    )
                    if item.get("one_skill_away"):
                        st.warning(f"One skill away: learn **{item['one_skill_away']}**")
                with top_b:
                    b1, b2 = st.columns(2)
                    if b1.button("Like", key=f"up_{item['job_id']}", help="Thumbs up"):
                        api_request(
                            "POST",
                            "/feedback",
                            headers=auth_headers,
                            json={"job_id": item["job_id"], "signal": 1},
                        )
                        st.session_state.pop("latest_matches", None)
                        st.rerun()
                    if b2.button("Skip", key=f"down_{item['job_id']}", help="Thumbs down"):
                        api_request(
                            "POST",
                            "/feedback",
                            headers=auth_headers,
                            json={"job_id": item["job_id"], "signal": -1},
                        )
                        st.session_state.pop("latest_matches", None)
                        st.rerun()

        osa_jobs = latest.get("one_skill_away_jobs", [])
        if osa_jobs:
            st.markdown("#### One Skill Away Highlights")
            for osa in osa_jobs[:5]:
                st.markdown(
                    f"- **[{osa['title']} at {osa['company']}]({osa['url']})** — missing `{osa['one_skill_away']}`"
                )

with col_right:
    st.subheader("3. Chat with SkillSignal Agent")
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("limited_mode"):
                st.caption("Limited mode: using deterministic fallback planner (LLM unavailable or daily budget reached).")
            if msg.get("tool_calls"):
                with st.expander("Tool Calls & Memory"):
                    st.json({"tool_calls": msg["tool_calls"], "memory": msg.get("memory", {})})

    prompt = st.chat_input("Ask e.g. 'remote Python roles I'm one skill away from' or 'what skills do I have?'")
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_history"][:-1]
        ]
        resp = api_request(
            "POST",
            "/chat",
            headers=auth_headers,
            json={
                "message": prompt,
                "history": history_payload,
            },
        )
        if resp:
            answer = resp["answer"]
            msg_entry = {
                "role": "assistant",
                "content": answer,
                "tool_calls": resp.get("tool_calls", []),
                "memory": resp.get("memory", {}),
                "limited_mode": bool(resp.get("limited_mode", False)),
            }
            st.session_state["chat_history"].append(msg_entry)
            with st.chat_message("assistant"):
                st.markdown(answer)
                if msg_entry["limited_mode"]:
                    st.caption("Limited mode: using deterministic fallback planner (LLM unavailable or daily budget reached).")
                if msg_entry["tool_calls"]:
                    with st.expander("Tool Calls & Memory"):
                        st.json({"tool_calls": msg_entry["tool_calls"], "memory": msg_entry["memory"]})
