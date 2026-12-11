"""Tests for P7: admin key on /ingest, rate limits, resume upload caps, LLM budget, and chat caps."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import llm as llm_module
from app.config import clear_settings_cache
from app.db import init_db, reset_db_engine
from app.limits import check_guest_rate_limit, reset_limits
from app.llm import LLMToolResponse
from app.main import app
from app.schemas import ChatMessage, ChatRequest, ResumeParsed
from ingestion import run as ingest_run
from ingestion.sources import FetchResult, JobSource


def _setup_env(tmp_path: Path, monkeypatch, **extra_env: str):
    db_file = tmp_path / "test_p7.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    for k, v in extra_env.items():
        monkeypatch.setenv(k, v)
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    init_db()


def test_ingest_admin_key_protection(tmp_path: Path, monkeypatch):
    _setup_env(tmp_path, monkeypatch)

    class _OkSource(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(jobs=[], ok=True)

    monkeypatch.setattr(ingest_run, "build_default_sources", lambda: [_OkSource()])

    with TestClient(app) as client:
        # Unset ADMIN_API_KEY -> /ingest disabled (403)
        assert client.post("/ingest").status_code == 403

        monkeypatch.setenv("ADMIN_API_KEY", "super-secret")
        clear_settings_cache()

        assert client.post("/ingest").status_code == 403
        assert client.post("/ingest", headers={"X-Admin-Key": "wrong"}).status_code == 403
        resp = client.post("/ingest", headers={"X-Admin-Key": "super-secret"})
        assert resp.status_code == 200


def test_rate_limits_chat_resume_and_guest(tmp_path: Path, monkeypatch):
    _setup_env(
        tmp_path,
        monkeypatch,
        RATE_LIMIT_CHAT_PER_HOUR="2",
        RATE_LIMIT_RESUME_PER_HOUR="2",
        RATE_LIMIT_GUEST_PER_HOUR="2",
    )

    with TestClient(app) as client:
        a1 = client.post("/auth/guest")
        a2 = client.post("/auth/guest")
        assert a1.status_code == 200 and a2.status_code == 200
        g3 = client.post("/auth/guest")
        assert g3.status_code == 429
        assert int(g3.headers["Retry-After"]) >= 1

        h1 = {"Authorization": f"Bearer {a1.json()['access_token']}"}
        h2 = {"Authorization": f"Bearer {a2.json()['access_token']}"}

        assert client.post("/resume", headers=h1, data={"raw_text": "Python SQL"}).status_code == 200
        assert client.post("/resume", headers=h1, data={"raw_text": "Python FastAPI"}).status_code == 200
        r3 = client.post("/resume", headers=h1, data={"raw_text": "Python Docker"})
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1

        assert client.post("/chat", headers=h1, json={"message": "python jobs"}).status_code == 200
        assert client.post("/chat", headers=h1, json={"message": "sql jobs"}).status_code == 200
        c3 = client.post("/chat", headers=h1, json={"message": "docker jobs"})
        assert c3.status_code == 429
        assert int(c3.headers["Retry-After"]) >= 1

        # Different user has independent quota
        assert client.post("/chat", headers=h2, json={"message": "python jobs"}).status_code == 200

    check_guest_rate_limit("1.2.3.4", 2)
    check_guest_rate_limit("1.2.3.4", 2)
    with pytest.raises(HTTPException) as exc_info:
        check_guest_rate_limit("1.2.3.4", 2)
    assert exc_info.value.status_code == 429
    assert int(exc_info.value.headers["Retry-After"]) >= 1


def test_resume_upload_caps_size_type_pages_and_truncation(tmp_path: Path, monkeypatch):
    _setup_env(tmp_path, monkeypatch, RATE_LIMIT_RESUME_PER_HOUR="20")

    captured_prompts: list[str] = []
    orig_parse = llm_module.parse_structured

    def spy_parse(prompt, schema_cls, **kwargs):
        captured_prompts.append(prompt)
        return orig_parse(prompt, schema_cls, **kwargs)

    monkeypatch.setattr("app.main.parse_structured", spy_parse)

    # Build a 21-page blank PDF in memory
    writer = PdfWriter()
    for _ in range(21):
        writer.add_blank_page(width=200, height=200)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    pdf_21_pages = pdf_buf.getvalue()

    oversized_bytes = b"a" * (2 * 1024 * 1024 + 10)
    long_text = "Python FastAPI " + ("x" * 10000)

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        # Reject unsupported content type
        bad_type = client.post(
            "/resume",
            headers=h,
            files={"file": ("photo.png", b"fake-png", "image/png")},
        )
        assert bad_type.status_code == 415

        # Reject > 2 MB file
        too_big = client.post(
            "/resume",
            headers=h,
            files={"file": ("big.txt", oversized_bytes, "text/plain")},
        )
        assert too_big.status_code == 413

        # Reject > 20 page PDF
        too_many_pages = client.post(
            "/resume",
            headers=h,
            files={"file": ("long.pdf", pdf_21_pages, "application/pdf")},
        )
        assert too_many_pages.status_code == 400

        # Truncate extracted text to 8000 chars before LLM call
        ok = client.post("/resume", headers=h, data={"raw_text": long_text})
        assert ok.status_code == 200
        assert len(captured_prompts[-1]) == 8000


def test_daily_llm_budget_falls_back_and_sets_limited_mode(tmp_path: Path, monkeypatch):
    _setup_env(
        tmp_path,
        monkeypatch,
        LLM_PROVIDER="openai",
        LLM_API_KEY="test-key",
        MAX_LLM_CALLS_PER_DAY="1",
    )

    monkeypatch.setattr(
        llm_module,
        "_call_openai_json",
        lambda *args, **kwargs: '{"skills": ["python"], "years_experience": 2, "roles": ["Backend Engineer"], "preferred_locations": ["Remote"]}',
    )

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        # 1st LLM call uses the single allowed call in budget
        r1 = client.post("/resume", headers=h, data={"raw_text": "Python engineer"})
        assert r1.status_code == 200

        # 2nd structured parse exceeds daily budget -> falls back deterministically without calling OpenAI
        parsed = llm_module.parse_structured("Python FastAPI SQL engineer", ResumeParsed)
        assert "python" in parsed.skills

        # Chat exceeds daily budget -> deterministic planner + limited_mode=True
        chat_res = client.post("/chat", headers=h, json={"message": "python jobs"})
        assert chat_res.status_code == 200
        assert chat_res.json()["limited_mode"] is True


def test_chat_message_length_and_history_caps(tmp_path: Path, monkeypatch):
    _setup_env(
        tmp_path,
        monkeypatch,
        LLM_PROVIDER="openai",
        LLM_API_KEY="test-key",
        MAX_LLM_CALLS_PER_DAY="50",
    )

    seen_message_counts: list[int] = []

    def fake_call_tools(messages, tools, system_prompt):
        seen_message_counts.append(len(messages))
        return LLMToolResponse(content="Grounded reply.", tool_calls=[])

    monkeypatch.setattr("agent.agent.call_llm_with_tools", fake_call_tools)

    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"}
        for i in range(15)
    ]

    with TestClient(app) as client:
        h = {"Authorization": f"Bearer {client.post('/auth/guest').json()['access_token']}"}
        too_long = client.post("/chat", headers=h, json={"message": "x" * 1001})
        assert too_long.status_code == 422

        ok = client.post("/chat", headers=h, json={"message": "hello", "history": history})
        assert ok.status_code == 200
        assert ok.json()["limited_mode"] is False
        # 10 capped history messages + 1 current user message = 11
        assert seen_message_counts[-1] == 11

    req = ChatRequest(
        message="hi",
        history=[ChatMessage(role="user", content=f"m{i}") for i in range(14)],
    )
    assert len(req.history) == 10
    assert req.history[0].content == "m4"
