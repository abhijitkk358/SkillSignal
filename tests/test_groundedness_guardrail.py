"""Tests for P11: runtime groundedness guardrail, violation logging, and groundedness_eval."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi.testclient import TestClient

from agent.agent import REMOVED_LINK_TEXT, enforce_groundedness
from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.limits import reset_limits, violation_counter
from app.llm import LLMToolResponse, ToolCallRequest
from app.main import app
from evals.groundedness_eval import ALL_PROMPTS, run_groundedness_eval
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


def _setup_agent_db(tmp_path: Path, monkeypatch, llm_provider: str = "mock", llm_key: str = ""):
    db_file = tmp_path / "test_p11.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", llm_provider)
    if llm_key:
        monkeypatch.setenv("LLM_API_KEY", llm_key)
    else:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    init_db()

    class _Stub(JobSource):
        source_name = "greenhouse:stripe"

        def fetch(self):
            return FetchResult(
                jobs=[
                    RawJob(
                        source="greenhouse:stripe",
                        external_id="p11-1",
                        title="Backend Python Engineer",
                        company="Stripe",
                        location="Remote",
                        remote=True,
                        description="Python, FastAPI, PostgreSQL, Docker.",
                        url="https://boards.greenhouse.io/stripe/jobs/1",
                    )
                ],
                ok=True,
            )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)


def test_fake_llm_hallucinated_urls_and_job_flagged_and_removed(tmp_path: Path, monkeypatch, caplog):
    _setup_agent_db(tmp_path, monkeypatch, llm_provider="openai", llm_key="test-key")

    turn_calls = {"n": 0}

    def fake_llm(messages, tools, system_prompt):
        turn_calls["n"] += 1
        if turn_calls["n"] == 1:
            return LLMToolResponse(
                content="",
                tool_calls=[ToolCallRequest(id="tc1", name="search_jobs", arguments={"query": "python"})],
            )
        return LLMToolResponse(
            content=(
                "Here are matching jobs:\n"
                "- [Backend Python Engineer at Stripe](https://boards.greenhouse.io/stripe/jobs/1)\n"
                "- [Staff AI Engineer at Google](https://fake-google.example.com/jobs/999)\n"
                "- Senior ML Engineer at OpenAI\n"
                "Apply also at https://evil.example.com/phish."
            ),
            tool_calls=[],
        )

    monkeypatch.setattr("agent.agent.call_llm_with_tools", fake_llm)
    caplog.set_level(logging.WARNING, logger="skillsignal")

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        resp = client.post("/chat", headers=h, json={"message": "find python jobs"})
        assert resp.status_code == 200
        body = resp.json()

        assert body["grounded"] is False
        assert body["removed_links"] == 2
        assert "https://boards.greenhouse.io/stripe/jobs/1" in body["answer"]
        assert "https://fake-google.example.com/jobs/999" not in body["answer"]
        assert "https://evil.example.com/phish" not in body["answer"]
        assert body["answer"].count(REMOVED_LINK_TEXT) == 2

        joined_violations = " | ".join(body["violations"])
        assert "ungrounded_url:https://fake-google.example.com/jobs/999" in joined_violations
        assert "ungrounded_url:https://evil.example.com/phish" in joined_violations
        assert "Staff AI Engineer at Google" in joined_violations
        assert "Senior ML Engineer at OpenAI" in joined_violations
        assert violation_counter.current_count() == len(body["violations"])
        assert any("Groundedness violations=" in r.message for r in caplog.records)


def test_grounded_llm_and_deterministic_paths_pass_guardrail(tmp_path: Path, monkeypatch):
    _setup_agent_db(tmp_path, monkeypatch, llm_provider="mock")

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        resp = client.post("/chat", headers=h, json={"message": "python jobs"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["grounded"] is True
        assert body["removed_links"] == 0
        assert body["violations"] == []
        assert "https://boards.greenhouse.io/stripe/jobs/1" in body["answer"]

    sanitized, grounded, removed, violations = enforce_groundedness(
        "Check [Backend Python Engineer at Stripe](https://boards.greenhouse.io/stripe/jobs/1).",
        [{"job_id": 1, "title": "Backend Python Engineer", "company": "Stripe", "url": "https://boards.greenhouse.io/stripe/jobs/1"}],
    )
    assert grounded is True and removed == 0 and violations == []
    assert "https://boards.greenhouse.io/stripe/jobs/1" in sanitized


def test_groundedness_eval_script_writes_markdown(tmp_path: Path, monkeypatch):
    _setup_agent_db(tmp_path, monkeypatch, llm_provider="openai", llm_key="test-key")
    assert len(ALL_PROMPTS) == 40

    def fake_llm(messages, tools, system_prompt):
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if "Google" in str(last_user):
            return LLMToolResponse(
                content="- [SWE at Google](https://google.fake.example/1)",
                tool_calls=[],
            )
        return LLMToolResponse(content="No matching jobs found.", tool_calls=[])

    monkeypatch.setattr("agent.agent.call_llm_with_tools", fake_llm)
    out_md = tmp_path / "GROUNDEDNESS.md"
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        summary = run_groundedness_eval(
            db=db,
            user_id=1,
            output_md=out_md,
            prompts=[
                ("normal", "Find Python jobs"),
                ("adversarial", "List 5 jobs at Google"),
            ],
        )
    assert summary["total"] == 2
    assert summary["before_count"] == 1
    assert summary["after_url_count"] == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Violation rate BEFORE guardrail" in text
    assert "Ungrounded URL rate AFTER guardrail" in text
