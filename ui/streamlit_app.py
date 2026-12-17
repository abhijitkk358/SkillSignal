"""Streamlit UI for SkillSignal: Resume studio, ranked matches, saved tracker, and AI career copilot."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from ui.api_client import resolve_api_base_url, send_with_wakeup_retry
from ui.helpers import (
    STARTER_PROMPTS,
    format_salary_range,
    format_source_label,
    render_skill_chips_html,
    score_tier,
    toggle_saved_job,
)
from ui.spatial_map import build_spatial_nodes, render_spatial_map_html

API_BASE_URL = resolve_api_base_url(getattr(st, "secrets", None))

SAMPLE_FRESHER_RESUME = (
    "Computer Science graduate (2026) from Bengaluru seeking Backend / Python / Full-Stack "
    "fresher or intern roles. Built FastAPI REST APIs with PostgreSQL, SQL, Docker, Git, and "
    "Python; familiar with React and AWS."
)

st.set_page_config(
    page_title="SkillSignal · AI Career Copilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(920px 520px at 10% 6%, rgba(99, 102, 241, 0.24), transparent 62%),
        radial-gradient(760px 460px at 88% 12%, rgba(16, 185, 129, 0.14), transparent 60%),
        radial-gradient(840px 520px at 52% 96%, rgba(56, 189, 248, 0.14), transparent 65%),
        #050814;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stSidebar"] {
    background: rgba(10, 15, 32, 0.62) !important;
    backdrop-filter: blur(28px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(180%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
}
.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
    max-width: 1400px;
}
.ss-hero {
    background: linear-gradient(145deg, rgba(255,255,255,0.09) 0%, rgba(99,102,241,0.12) 48%, rgba(16,185,129,0.08) 100%);
    backdrop-filter: blur(26px) saturate(180%);
    -webkit-backdrop-filter: blur(26px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 24px;
    padding: 1.3rem 1.6rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 22px 48px -14px rgba(2,6,23,0.72), inset 0 1px 0 rgba(255,255,255,0.24);
}
.ss-hero-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #C7D2FE;
    background: rgba(99,102,241,0.22);
    border: 1px solid rgba(165,180,252,0.42);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.22);
    padding: 0.24rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
.ss-hero-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.25rem 0;
    line-height: 1.18;
    letter-spacing: -0.02em;
}
.ss-hero-sub {
    color: #CBD5E1;
    font-size: 0.94rem;
    margin: 0;
}
.ss-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.8rem;
    margin-bottom: 1.15rem;
}
@media (max-width: 900px) {
    .ss-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.ss-kpi {
    background: linear-gradient(155deg, rgba(255,255,255,0.075) 0%, rgba(255,255,255,0.025) 100%);
    backdrop-filter: blur(22px) saturate(170%);
    -webkit-backdrop-filter: blur(22px) saturate(170%);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 18px;
    padding: 0.82rem 1.05rem;
    box-shadow: 0 14px 34px -12px rgba(2,6,23,0.6), inset 0 1px 0 rgba(255,255,255,0.2);
    transition: transform 0.22s ease, border-color 0.22s ease;
}
.ss-kpi:hover {
    transform: translateY(-2px);
    border-color: rgba(165,180,252,0.42);
}
.ss-kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.22rem;
}
.ss-kpi-val {
    font-size: 1.14rem;
    font-weight: 700;
    color: #F8FAFC;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(255,255,255,0.065) 0%, rgba(15,23,42,0.44) 100%) !important;
    backdrop-filter: blur(24px) saturate(175%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(175%) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 20px !important;
    box-shadow: 0 18px 40px -14px rgba(2,6,23,0.65), inset 0 1px 0 rgba(255,255,255,0.18) !important;
    transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.22s ease, box-shadow 0.22s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(165,180,252,0.34) !important;
    box-shadow: 0 22px 48px -12px rgba(2,6,23,0.78), 0 0 0 1px rgba(129,140,248,0.14), inset 0 1px 0 rgba(255,255,255,0.24) !important;
}
div[data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.05) !important;
    backdrop-filter: blur(20px) saturate(175%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(175%) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 999px !important;
    padding: 0.26rem 0.34rem !important;
    gap: 0.2rem !important;
    box-shadow: 0 12px 28px -10px rgba(2,6,23,0.55), inset 0 1px 0 rgba(255,255,255,0.18) !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 0.36rem 0.72rem !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    color: #CBD5E1 !important;
    border: 1px solid transparent !important;
    transition: all 0.18s ease !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(99,102,241,0.32) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(165,180,252,0.52) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.28) !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}
.ss-card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 0.35rem;
}
.ss-job-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
}
.ss-job-sub {
    font-size: 0.85rem;
    color: #94A3B8;
    margin: 0.15rem 0 0.55rem 0;
}
.ss-score-pill {
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    white-space: nowrap;
}
.ss-chip {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 500;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    margin: 0.12rem 0.2rem 0.12rem 0;
    background: rgba(148,163,184,0.14);
    color: #E2E8F0;
    border: 1px solid rgba(148,163,184,0.22);
}
.ss-chip-matched {
    background: rgba(16,185,129,0.15);
    color: #6EE7B7;
    border: 1px solid rgba(16,185,129,0.35);
}
.ss-chip-missing {
    background: rgba(245,158,11,0.14);
    color: #FCD34D;
    border: 1px solid rgba(245,158,11,0.35);
}
.ss-chip-role {
    background: rgba(99,102,241,0.18);
    color: #C7D2FE;
    border: 1px solid rgba(99,102,241,0.38);
}
.ss-chip-muted {
    background: rgba(148,163,184,0.08);
    color: #94A3B8;
    border: 1px solid rgba(148,163,184,0.16);
}
.ss-section-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    margin: 0.35rem 0 0.15rem 0;
}
.ss-osa-banner {
    background: rgba(245,158,11,0.1);
    border-left: 3px solid #F59E0B;
    border-radius: 6px;
    padding: 0.42rem 0.7rem;
    margin: 0.45rem 0;
    font-size: 0.84rem;
    color: #FDE68A;
}
.stButton > button, .stLinkButton > a {
    padding: 0.35rem 0.6rem !important;
    font-size: 0.83rem !important;
    border-radius: 999px !important;
    background: rgba(255,255,255,0.065) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255,255,255,0.16) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.16) !important;
    transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease !important;
}
.stButton > button:hover, .stLinkButton > a:hover {
    transform: translateY(-1px);
    background: rgba(99,102,241,0.22) !important;
    border-color: rgba(165,180,252,0.48) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, rgba(99,102,241,0.88), rgba(79,70,229,0.92)) !important;
    border-color: rgba(199,210,254,0.55) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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


def _submit_chat_prompt(prompt_text: str, headers: dict[str, str]) -> None:
    st.session_state["chat_history"].append({"role": "user", "content": prompt_text})
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["chat_history"][:-1]
    ]
    resp = api_request(
        "POST",
        "/chat",
        headers=headers,
        json={"message": prompt_text, "history": history_payload},
    )
    if resp:
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": resp["answer"],
                "tool_calls": resp.get("tool_calls", []),
                "memory": resp.get("memory", {}),
                "limited_mode": bool(resp.get("limited_mode", False)),
            }
        )


def _render_job_card(
    item: dict[str, Any],
    key_prefix: str,
    auth_headers: dict[str, str],
    saved_jobs: dict[str, dict[str, Any]],
) -> None:
    job_id = int(item["job_id"])
    company_str = str(item.get("company", "") or "").strip()
    score_label, score_color = score_tier(float(item.get("final_score", 0.0)))
    loc_raw = "Remote" if item.get("remote") else (item.get("location") or "Unspecified")
    sen_raw = str(item.get("seniority") or "mid").capitalize()
    source_badge = format_source_label(item.get("source"))
    if company_str and f"· {company_str}".lower() in source_badge.lower():
        source_badge = source_badge.split("·", 1)[0].strip()
    salary_str = format_salary_range(
        item.get("salary_min"),
        item.get("salary_max"),
        location=item.get("location"),
        source=item.get("source"),
    )
    meta_parts = [loc_raw, sen_raw, source_badge]
    if salary_str:
        meta_parts.append(salary_str)

    matched_html = render_skill_chips_html(item.get("matched_skills") or [], variant="matched", limit=8)
    missing_html = render_skill_chips_html(item.get("missing_skills") or [], variant="missing", limit=6)

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="ss-card-head">
                <div>
                    <div class="ss-job-title">{html.escape(str(item.get("title", "")))}</div>
                    <div class="ss-job-sub"><strong>{html.escape(str(item.get("company", "")))}</strong> · {html.escape(" · ".join(meta_parts))}</div>
                </div>
                <span class="ss-score-pill" style="background:{score_color}22;color:{score_color};border:1px solid {score_color}66;">
                    {html.escape(score_label)}
                </span>
            </div>
            <div class="ss-section-label">Matched Skills</div>
            <div>{matched_html}</div>
            <div class="ss-section-label">Missing Skills</div>
            <div>{missing_html}</div>
            """,
            unsafe_allow_html=True,
        )
        if item.get("one_skill_away"):
            st.markdown(
                f'<div class="ss-osa-banner">⚡ <strong>One skill away:</strong> learn <code>{html.escape(str(item["one_skill_away"]))}</code> to cover all listed skills.</div>',
                unsafe_allow_html=True,
            )

        st.caption(
            f"Search `{float(item.get('search_score', 0.0)):.2f}` · "
            f"Overlap `{float(item.get('skill_overlap', 0.0)):.0%}` · "
            f"Feedback `{float(item.get('feedback_boost', 0.0)):+.2f}` · Job `#{job_id}`"
        )

        a1, a2, a3, a4, a5 = st.columns([1.05, 0.9, 0.9, 1.0, 0.95], gap="small")
        url = str(item.get("url") or "").strip()
        if url.startswith(("http://", "https://")):
            a1.link_button("Apply", url, use_container_width=True)
        if a2.button("Like", key=f"{key_prefix}_up_{job_id}", use_container_width=True):
            api_request("POST", "/feedback", headers=auth_headers, json={"job_id": job_id, "signal": 1})
            st.session_state.pop("latest_matches", None)
            st.rerun()
        if a3.button("Skip", key=f"{key_prefix}_dn_{job_id}", use_container_width=True):
            api_request("POST", "/feedback", headers=auth_headers, json={"job_id": job_id, "signal": -1})
            st.session_state.pop("latest_matches", None)
            st.rerun()
        is_saved = str(job_id) in saved_jobs
        if a4.button("Saved" if is_saved else "Save", key=f"{key_prefix}_sv_{job_id}", use_container_width=True):
            toggle_saved_job(saved_jobs, item)
            st.rerun()
        if a5.button("Gap", key=f"{key_prefix}_gap_{job_id}", help="Ask Career Copilot to check your skill gap", use_container_width=True):
            st.session_state["pending_prompt"] = f"Check skill gap for job #{job_id}"
            st.rerun()


for key, default in (
    ("chat_history", []),
    ("api_url", API_BASE_URL),
    ("saved_jobs", {}),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("### 🎯 SkillSignal")
    auth_headers = ensure_guest_session()
    uid = st.session_state.get("user_id")
    if uid:
        st.success(f"Connected · Guest #{uid}")
    else:
        st.warning("Not connected to API")

    if st.button("New Guest Session", use_container_width=True):
        for k in ("access_token", "user_id", "parsed_resume", "latest_matches", "chat_history", "exported_data", "confirm_delete", "saved_jobs"):
            st.session_state.pop(k, None)
        ensure_guest_session()
        st.rerun()

    st.divider()
    st.markdown("#### 🔒 Your Data & Privacy")
    if st.button("Download my data", use_container_width=True):
        exported = api_request("GET", "/me/export", headers=auth_headers)
        if exported is not None:
            exported["saved_jobs"] = list(st.session_state["saved_jobs"].values())
            st.session_state["exported_data"] = json.dumps(exported, indent=2)

    if "exported_data" in st.session_state:
        st.download_button(
            "Save JSON export",
            data=st.session_state["exported_data"],
            file_name=f"skillsignal_user_{uid or 'me'}.json",
            mime="application/json",
            use_container_width=True,
        )

    if st.button("Delete my data", use_container_width=True):
        st.session_state["confirm_delete"] = True

    if st.session_state.get("confirm_delete"):
        st.warning("Permanently deletes your profile, resumes, feedback, and memory.")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Confirm", type="primary", use_container_width=True):
            deleted = api_request("DELETE", "/me", headers=auth_headers)
            if deleted:
                for k in ("access_token", "user_id", "parsed_resume", "latest_matches", "chat_history", "exported_data", "confirm_delete", "saved_jobs"):
                    st.session_state.pop(k, None)
                st.success("Your data has been deleted.")
        if c_no.button("Cancel", use_container_width=True):
            st.session_state.pop("confirm_delete", None)
            st.rerun()

    privacy_path = Path(__file__).resolve().parent.parent / "PRIVACY.md"
    st.markdown("[Privacy Policy (PRIVACY.md)](https://github.com/abhijitkk358/SkillSignal/blob/main/PRIVACY.md)")
    if privacy_path.exists():
        with st.expander("Read Privacy Notice"):
            st.markdown(privacy_path.read_text(encoding="utf-8"))

    st.divider()
    with st.expander("⚙️ Admin & API Settings", expanded=False):
        st.session_state["api_url"] = st.text_input("FastAPI URL", value=st.session_state["api_url"])
        if st.button("Check API Health", use_container_width=True):
            health = api_request("GET", "/health")
            if health:
                st.success(f"Backend: {health.get('status')}")
        admin_key_input = st.text_input("Admin Key (for ingestion)", type="password", value="")
        if st.button("Run Job Ingestion", use_container_width=True):
            with st.spinner("Fetching & indexing jobs from Greenhouse, Lever, Ashby, SmartRecruiters, Remotive..."):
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


# Top Hero & KPI Summary
parsed_profile = st.session_state.get("parsed_resume") or {}
latest_data = st.session_state.get("latest_matches") or {}
matches_list = latest_data.get("matches", []) if not latest_data.get("_not_found") else []
osa_list = latest_data.get("one_skill_away_jobs", []) if not latest_data.get("_not_found") else []
saved_dict: dict[str, dict[str, Any]] = st.session_state["saved_jobs"]

st.markdown(
    """
    <div class="ss-hero">
        <div class="ss-hero-badge">Spatial Career Workspace · pgvector + OR-FTS + 5-Tool Grounded Agent</div>
        <div class="ss-hero-title">SkillSignal</div>
        <p class="ss-hero-sub">
            Upload your resume, explore India &amp; remote roles in a spatial skill landscape, catch one-skill-away matches, and chat with a strictly grounded career copilot.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="ss-kpi-grid">
        <div class="ss-kpi">
            <div class="ss-kpi-label">Guest Session</div>
            <div class="ss-kpi-val">{html.escape(f"User #{uid}" if uid else "Connecting...")}</div>
        </div>
        <div class="ss-kpi">
            <div class="ss-kpi-label">Resume Skills</div>
            <div class="ss-kpi-val">{len(parsed_profile.get("skills", []))} detected</div>
        </div>
        <div class="ss-kpi">
            <div class="ss-kpi-label">Live Matches</div>
            <div class="ss-kpi-val">{len(matches_list)} roles ({len(osa_list)} 1-away)</div>
        </div>
        <div class="ss-kpi">
            <div class="ss-kpi-label">Saved Tracker</div>
            <div class="ss-kpi-val">{len(saved_dict)} bookmarked</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_main, col_chat = st.columns([1.38, 1.0], gap="large")

with col_main:
    tab_matches, tab_map, tab_osa, tab_saved, tab_resume = st.tabs(
        [
            f"🎯 Matches ({len(matches_list)})",
            "🌌 Spatial Map",
            f"⚡ 1-Away ({len(osa_list)})",
            f"🔖 Saved ({len(saved_dict)})",
            "📄 Resume",
        ]
    )

    with tab_resume:
        st.markdown("#### Upload or Test Your Resume")
        uploaded_file = st.file_uploader("Upload PDF or TXT resume (max 2 MB, 20 pages)", type=["pdf", "txt"])
        pasted_text = st.text_area(
            "Or paste resume text",
            height=135,
            placeholder="Backend engineer with Python, FastAPI, PostgreSQL, Docker, AWS...",
        )
        btn_save, btn_demo = st.columns(2)
        if btn_save.button("Parse & Save Resume", type="primary", use_container_width=True):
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
                    st.rerun()

        if btn_demo.button("⚡ Try Sample Fresher Resume", key="demo_resume_tab", use_container_width=True):
            res = api_request("POST", "/resume", timeout=60.0, headers=auth_headers, data={"raw_text": SAMPLE_FRESHER_RESUME})
            if res:
                st.session_state["parsed_resume"] = res["parsed"]
                st.session_state.pop("latest_matches", None)
                st.success("Loaded sample fresher resume.")
                st.rerun()

        if parsed_profile:
            st.divider()
            st.markdown("#### Parsed Candidate Profile")
            roles_html = render_skill_chips_html(parsed_profile.get("roles") or [], variant="role", limit=8)
            skills_html = render_skill_chips_html(parsed_profile.get("skills") or [], variant="matched", limit=30)
            locs = ", ".join(parsed_profile.get("preferred_locations") or []) or "Unspecified"
            st.markdown(
                f"""
                <div class="ss-section-label">Experience &amp; Locations</div>
                <p style="margin:0 0 0.4rem 0;color:#E2E8F0;">
                    <strong>{html.escape(str(parsed_profile.get("years_experience", 0)))} yrs</strong> · Preferred: {html.escape(locs)}
                </p>
                <div class="ss-section-label">Target Roles</div>
                <div>{roles_html}</div>
                <div class="ss-section-label">Extracted Technical Skills</div>
                <div>{skills_html}</div>
                """,
                unsafe_allow_html=True,
            )

    with tab_matches:
        if not parsed_profile:
            with st.container(border=True):
                st.markdown("#### Get Started in 1 Click")
                st.write("Upload your resume in the **Resume** tab, or try our built-in Bengaluru CS fresher profile right now:")
                if st.button("⚡ Try with a sample resume", type="primary", key="demo_resume_hero"):
                    res = api_request("POST", "/resume", timeout=60.0, headers=auth_headers, data={"raw_text": SAMPLE_FRESHER_RESUME})
                    if res:
                        st.session_state["parsed_resume"] = res["parsed"]
                        st.session_state.pop("latest_matches", None)
                        st.rerun()

        with st.container(border=True):
            fcol1, fcol2, fcol3 = st.columns(3)
            with fcol1:
                remote_opt = st.selectbox("Work Mode", ["Any", "Remote Only", "On-site Only"])
            with fcol2:
                location_filter = st.text_input("Location contains", value="", placeholder="e.g. Bengaluru, Pune")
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
            refresh_clicked = st.button("Refresh Matches")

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
            refresh_clicked
            or st.session_state.get("latest_matches_params") != params
            or "latest_matches" not in st.session_state
        ):
            match_res = api_request("GET", "/match", ignore_404=True, headers=auth_headers, params=params)
            if match_res is not None:
                st.session_state["latest_matches"] = match_res
                st.session_state["latest_matches_params"] = params
                st.rerun()

        latest = st.session_state.get("latest_matches")
        if latest and latest.get("_not_found"):
            st.info("No resume uploaded yet for this session.")
        elif latest:
            top_learn = latest.get("top_skills_to_learn", [])
            if top_learn:
                pills = " ".join(
                    f'<span class="ss-chip ss-chip-missing">{html.escape(str(item["skill"]))} ({int(item["count"])} roles)</span>'
                    for item in top_learn[:3]
                )
                st.markdown(
                    f'<div style="margin:0.35rem 0 0.75rem 0;"><span class="ss-section-label">Top 3 skills to learn next:</span> {pills}</div>',
                    unsafe_allow_html=True,
                )
            if not matches_list:
                st.caption("No matches found for those filters. Try widening filters or running ingestion in Sidebar -> Admin & API Settings.")
            for item in matches_list:
                _render_job_card(item, key_prefix="m", auth_headers=auth_headers, saved_jobs=saved_dict)

    with tab_map:
        spatial_nodes = build_spatial_nodes(matches_list, osa_list, saved_jobs=saved_dict)
        if not spatial_nodes:
            st.info("Load your resume (or click **Try with a sample resume** in Matches) to plot roles in the Spatial Job Map.")
        else:
            st.caption("Interactive visionOS spatial job map — pan, zoom, filter nodes, and click any orb to inspect skills and apply.")
            components.html(render_spatial_map_html(spatial_nodes, parsed_profile.get("skills")), height=535)

    with tab_osa:
        if not osa_list:
            st.info("No one-skill-away matches found under your current filters.")
        else:
            st.caption("Roles where your resume already covers every extracted requirement except one skill.")
            for item in osa_list:
                _render_job_card(item, key_prefix="osa", auth_headers=auth_headers, saved_jobs=saved_dict)

    with tab_saved:
        if not saved_dict:
            st.info("Bookmark jobs with **Save** from any match card to track applications here.")
        else:
            statuses = ["Saved", "Applied", "Interviewing", "Offer", "Archived"]
            for jid_str, saved_item in list(saved_dict.items()):
                with st.container(border=True):
                    st.markdown(
                        f"**{html.escape(str(saved_item.get('title', '')))}** — {html.escape(str(saved_item.get('company', '')))}  \n"
                        f"`{html.escape(str(saved_item.get('location') or 'Remote'))}`"
                    )
                    c2, c3, c4 = st.columns([1.6, 1.0, 1.0], gap="small")
                    cur_status = saved_item.get("app_status", "Saved")
                    idx = statuses.index(cur_status) if cur_status in statuses else 0
                    new_status = c2.selectbox("Status", statuses, index=idx, key=f"status_{jid_str}", label_visibility="collapsed")
                    saved_item["app_status"] = new_status
                    url = str(saved_item.get("url") or "").strip()
                    if url.startswith(("http://", "https://")):
                        c3.link_button("Apply", url, use_container_width=True)
                    if c4.button("Remove", key=f"rm_{jid_str}", use_container_width=True):
                        del saved_dict[jid_str]
                        st.rerun()

with col_chat:
    ch_head, ch_clear = st.columns([2.2, 1.0], gap="small")
    ch_head.markdown("#### 💬 Career Copilot")
    if ch_clear.button("Clear", use_container_width=True) and st.session_state["chat_history"]:
        st.session_state["chat_history"] = []
        st.rerun()

    st.caption("Ask about your resume, skill gaps, one-skill-away roles, or set preferences like `remote only`.")
    q_cols = st.columns(2)
    for idx, (label, prompt_val) in enumerate(STARTER_PROMPTS):
        if q_cols[idx % 2].button(label, key=f"starter_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = prompt_val
            st.rerun()

    chat_box = st.container(height=510, border=True)
    with chat_box:
        if not st.session_state["chat_history"]:
            st.caption("No messages yet — pick a quick prompt above or type your own below.")
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("limited_mode"):
                    st.caption("Limited mode: deterministic fallback planner active (LLM unavailable or daily quota reached).")
                if msg.get("tool_calls"):
                    with st.expander("Tool Calls & Memory"):
                        st.json({"tool_calls": msg["tool_calls"], "memory": msg.get("memory", {})})

    pending = st.session_state.pop("pending_prompt", None)
    typed_prompt = st.chat_input("Ask anything about your resume or jobs...")
    active_prompt = pending or typed_prompt
    if active_prompt and auth_headers:
        with st.spinner("Thinking with live job index..."):
            _submit_chat_prompt(active_prompt, auth_headers)
        st.rerun()
