"""Streamlit UI for SkillSignal: Resume upload, ranked matches with feedback, and agent chat."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="SkillSignal", page_icon="🎯", layout="wide")


def api_request(
    method: str,
    path: str,
    ignore_404: bool = False,
    timeout: float = 30.0,
    **kwargs: Any,
) -> dict[str, Any] | None:
    url = f"{st.session_state.get('api_url', API_BASE_URL).rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method, url, **kwargs)
            if ignore_404 and resp.status_code == 404:
                return {"_not_found": True}
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        st.error(f"API error ({method} {path}): {exc}")
        return None


if "user_id" not in st.session_state:
    st.session_state["user_id"] = 1
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "api_url" not in st.session_state:
    st.session_state["api_url"] = API_BASE_URL

with st.sidebar:
    st.title("SkillSignal")
    st.caption("Hybrid job search + personalised ranking + 4-tool agent")
    st.session_state["api_url"] = st.text_input("FastAPI URL", value=st.session_state["api_url"])
    st.session_state["user_id"] = int(
        st.number_input("User ID", min_value=1, value=st.session_state["user_id"], step=1)
    )
    if st.button("Check API Health"):
        health = api_request("GET", "/health")
        if health:
            st.success(f"Backend: {health.get('status')}")

    if st.button("Run Job Ingestion"):
        with st.spinner("Fetching & indexing jobs from Greenhouse, Lever, Remotive..."):
            ing = api_request("POST", "/ingest", timeout=180.0, json={"max_llm_parse": 500, "use_llm": True})
            if ing:
                st.success(
                    f"Fetched {ing['fetched']} | Inserted {ing['inserted']} | "
                    f"Updated {ing['updated']} | Skipped {ing['skipped_unchanged']}"
                )
                st.session_state.pop("latest_matches", None)

st.title("SkillSignal: Job-Matching Agent")

col_left, col_right = st.columns([1.15, 1.0], gap="large")

with col_left:
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader("Upload PDF or TXT resume", type=["pdf", "txt"])
    pasted_text = st.text_area(
        "Or paste resume text",
        height=130,
        placeholder="Backend engineer with Python, FastAPI, PostgreSQL, Docker, AWS...",
    )
    if st.button("Parse & Save Resume", type="primary"):
        data = {"user_id": str(st.session_state["user_id"])}
        files = None
        if uploaded_file is not None:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")}
        elif pasted_text.strip():
            data["raw_text"] = pasted_text.strip()
        else:
            st.warning("Upload a file or paste resume text first.")
            data = {}

        if data:
            res = api_request("POST", "/resume", timeout=60.0, data=data, files=files)
            if res:
                st.session_state["parsed_resume"] = res["parsed"]
                st.session_state.pop("latest_matches", None)
                st.success(f"Resume saved (resume_id={res['resume_id']})")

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
        salary_floor = st.number_input("Min Salary ($)", min_value=0, value=0, step=10000)

    params: dict[str, Any] = {"limit": 10}
    if remote_opt == "Remote Only":
        params["remote"] = True
    elif remote_opt == "On-site Only":
        params["remote"] = False
    if location_filter.strip():
        params["location"] = location_filter.strip()
    if salary_floor > 0:
        params["salary_min"] = int(salary_floor)

    if st.button("Refresh Matches") or "latest_matches" not in st.session_state:
        match_res = api_request("GET", f"/match/{st.session_state['user_id']}", ignore_404=True, params=params)
        if match_res is not None:
            st.session_state["latest_matches"] = match_res

    latest = st.session_state.get("latest_matches")
    if latest and latest.get("_not_found"):
        st.info("Upload a resume in Section 1 to view your ranked matches.")
    elif latest:
        matches = latest.get("matches", [])
        if not matches:
            st.caption("No matches yet. Upload a resume and run ingestion.")
        for item in matches:
            with st.container(border=True):
                top_a, top_b = st.columns([4, 1.3])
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
                        f"Matched: `{', '.join(item['matched_skills']) or 'none'}` | "
                        f"Missing: `{', '.join(item['missing_skills']) or 'none'}`"
                    )
                    if item.get("one_skill_away"):
                        st.warning(f"One skill away: learn **{item['one_skill_away']}**")
                with top_b:
                    b1, b2 = st.columns(2)
                    if b1.button("👍", key=f"up_{item['job_id']}"):
                        api_request(
                            "POST",
                            "/feedback",
                            json={"user_id": st.session_state["user_id"], "job_id": item["job_id"], "signal": 1},
                        )
                        st.session_state.pop("latest_matches", None)
                        st.rerun()
                    if b2.button("👎", key=f"down_{item['job_id']}"):
                        api_request(
                            "POST",
                            "/feedback",
                            json={"user_id": st.session_state["user_id"], "job_id": item["job_id"], "signal": -1},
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

    prompt = st.chat_input("Ask e.g. 'remote Python roles I'm one skill away from' or 'remote only'")
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        resp = api_request(
            "POST",
            "/chat",
            json={
                "user_id": st.session_state["user_id"],
                "message": prompt,
                "history": st.session_state["chat_history"][:-1],
            },
        )
        if resp:
            answer = resp["answer"]
            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)
                if resp.get("tool_calls"):
                    with st.expander("Tool Calls & Memory"):
                        st.json({"tool_calls": resp["tool_calls"], "memory": resp.get("memory", {})})
