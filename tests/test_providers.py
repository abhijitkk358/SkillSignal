"""Tests for P8: openai_compatible providers, response_format fallback, hosted embeddings, and startup validation."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
from fastapi.testclient import TestClient

from agent.tools import TOOL_SCHEMAS
from app.config import clear_settings_cache
from app.db import reset_db_engine
from app.embeddings import embed_texts, validate_embedding_dimension
from app.limits import reset_limits
from app.llm import _UNSUPPORTED_RESPONSE_FORMAT, call_llm_with_tools, parse_structured
from app.main import app
from app.schemas import JobParsed


class _FakeBadRequestError(Exception):
    status_code = 400


def _reset_env(monkeypatch, tmp_path: Path, **env: str):
    db_file = tmp_path / "test_p8.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    clear_settings_cache()
    reset_db_engine()
    reset_limits()
    _UNSUPPORTED_RESPONSE_FORMAT.clear()


def test_openai_compatible_json_and_response_format_fallback(monkeypatch, tmp_path: Path):
    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="openai_compatible",
        LLM_BASE_URL="https://api.groq.com/openai/v1",
        LLM_MODEL="llama-3.3-70b-versatile",
        LLM_API_KEY="groq-secret-key",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_DIM="384",
    )

    seen_init: list[dict] = []
    calls: list[dict] = []
    responses = [
        _FakeBadRequestError("response_format is not supported for this model"),
        "not json yet",
        '{"title": "Backend Engineer", "skills": ["Python", "SQL"], "seniority": "mid", "remote": true}',
    ]

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            nxt = responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=nxt, tool_calls=[]))])

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen_init.append(kwargs)
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    parsed = parse_structured("Backend Engineer with Python and SQL", JobParsed, max_retries=2)
    assert parsed.title == "Backend Engineer"
    assert parsed.skills == ["python", "sql"]
    assert seen_init[0]["base_url"] == "https://api.groq.com/openai/v1"
    assert seen_init[0]["api_key"] == "groq-secret-key"
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert "response_format" not in calls[2]


def test_openai_compatible_tool_calling_and_fallback(monkeypatch, tmp_path: Path):
    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="openai_compatible",
        LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        LLM_MODEL="gemini-2.5-flash",
        LLM_API_KEY="gemini-secret-key",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_DIM="384",
    )

    seen_init: list[dict] = []
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if "tools" in kwargs:
                raise _FakeBadRequestError("tools parameter is not supported")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"tool_call": {"name": "search_jobs", "arguments": {"query": "python"}}}',
                            tool_calls=[],
                        )
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen_init.append(kwargs)
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    res = call_llm_with_tools(
        messages=[{"role": "user", "content": "find python jobs"}],
        tools=TOOL_SCHEMAS,
        system_prompt="You are SkillSignal.",
    )
    assert seen_init[0]["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "search_jobs"
    assert res.tool_calls[0].arguments == {"query": "python"}
    assert "tools" in calls[0]
    assert "tools" not in calls[1]


def test_hosted_embeddings_and_startup_dimension_validation_and_log(monkeypatch, tmp_path: Path, caplog):
    secret_key = "super-secret-embedding-key"
    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="mock",
        LLM_MODEL="mock-model",
        EMBEDDING_PROVIDER="openai_compatible",
        EMBEDDING_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        EMBEDDING_API_KEY=secret_key,
        EMBEDDING_MODEL="text-embedding-004",
        EMBEDDING_DIM="768",
    )

    seen_init: list[dict] = []
    returned_dim = {"n": 768}

    class _FakeEmbeddings:
        def create(self, model, input):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.1] * returned_dim["n"]) for _ in input]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen_init.append(kwargs)
            self.embeddings = _FakeEmbeddings()

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    vecs = embed_texts(["hello world"])
    assert len(vecs) == 1 and len(vecs[0]) == 768
    assert seen_init[0]["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert seen_init[0]["api_key"] == secret_key

    # Startup succeeds and logs provider, model, and dim without leaking secrets
    caplog.set_level(logging.INFO, logger="skillsignal")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    startup_logs = [rec.message for rec in caplog.records if "SkillSignal startup:" in rec.message]
    assert len(startup_logs) == 1
    assert "embedding_provider=openai_compatible" in startup_logs[-1]
    assert "embedding_model=text-embedding-004" in startup_logs[-1]
    assert "embedding_dim=768" in startup_logs[-1]
    assert secret_key not in startup_logs[-1]

    # Dimension mismatch fails loudly at startup / validation
    returned_dim["n"] = 1536
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        validate_embedding_dimension()
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        with TestClient(app):
            pass


def test_gemini_embedding_passes_dimensions_and_normalizes(monkeypatch, tmp_path: Path):
    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="openai_compatible",
        EMBEDDING_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        EMBEDDING_API_KEY="gemini-key",
        EMBEDDING_MODEL="gemini-embedding-001",
        EMBEDDING_DIM="1536",
    )

    seen_calls: list[dict] = []

    class _FakeEmbeddings:
        def create(self, **kwargs):
            seen_calls.append(kwargs)
            dim = int(kwargs.get("dimensions", 3072))
            return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0] * dim) for _ in kwargs["input"]])

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.embeddings = _FakeEmbeddings()

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    vecs = embed_texts(["hello gemini"])
    assert seen_calls[0]["model"] == "gemini-embedding-001"
    assert seen_calls[0]["dimensions"] == 1536
    assert len(vecs[0]) == 1536
    norm_sq = sum(x * x for x in vecs[0])
    assert abs(norm_sq - 1.0) < 1e-4


def test_embeddings_retries_on_429(monkeypatch, tmp_path: Path):
    import app.embeddings as emb_mod

    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="openai_compatible",
        EMBEDDING_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        EMBEDDING_API_KEY="gemini-key",
        EMBEDDING_MODEL="gemini-embedding-001",
        EMBEDDING_DIM="1536",
    )

    class _RateLimitErr(Exception):
        status_code = 429

    attempts = {"n": 0}
    slept: list[float] = []

    class _FakeEmbeddings:
        def create(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise _RateLimitErr("Quota exceeded. Please retry in 14.2s.")
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0] * 1536)])

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.embeddings = _FakeEmbeddings()

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(emb_mod.time, "sleep", slept.append)

    vecs = embed_texts(["retry test"])
    assert attempts["n"] == 2
    assert slept == [16.0]
    assert len(vecs[0]) == 1536


def test_tool_schemas_single_type_and_agent_chat_fallback_on_provider_error(monkeypatch, tmp_path: Path):
    from agent.agent import run_agent_chat
    from agent.tools import tool_save_preference
    from app.db import get_session_factory, init_db

    for schema in TOOL_SCHEMAS:
        props = schema["function"]["parameters"].get("properties", {})
        for pdef in props.values():
            if "type" in pdef:
                assert isinstance(pdef["type"], str)

    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="openai_compatible",
        LLM_MODEL="gemini-3.5-flash-lite",
        LLM_API_KEY="gemini-key",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_DIM="384",
    )
    init_db()
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        saved = tool_save_preference(db, user_id=1, key="remote_only", value="true")
        assert saved["preferences"]["remote_only"] is True
        saved_sal = tool_save_preference(db, user_id=1, key="salary_min", value="120000")
        assert saved_sal["preferences"]["salary_min"] == 120000

        def broken_llm(*args, **kwargs):
            raise _FakeBadRequestError("400 tool schema error")

        monkeypatch.setattr("agent.agent.call_llm_with_tools", broken_llm)
        resp = run_agent_chat(db=db, user_id=1, message="find python jobs")
        assert resp.limited_mode is True
        assert resp.grounded is True


def test_gemini_thought_signature_preserved_across_tool_turns(monkeypatch, tmp_path: Path):
    from agent.agent import run_agent_chat
    from app.db import get_session_factory, init_db
    from app.models import Resume, User

    _reset_env(
        monkeypatch,
        tmp_path,
        LLM_PROVIDER="openai_compatible",
        LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        LLM_MODEL="gemini-3.5-flash-lite",
        LLM_API_KEY="gemini-key",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_DIM="384",
    )
    init_db()

    captured_messages: list[list[dict]] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            captured_messages.append(kwargs["messages"])
            if len(captured_messages) == 1:
                tc = SimpleNamespace(
                    id="call_gem_1",
                    type="function",
                    function=SimpleNamespace(name="get_my_resume", arguments="{}"),
                    extra_content={"google": {"thought_signature": "sig_token_abc"}},
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="You have 2 years of Python experience.", tool_calls=[]))]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        u = User(name="gem-user")
        db.add(u)
        db.flush()
        db.add(
            Resume(
                user_id=u.id,
                raw_text="Python FastAPI 2 years experience",
                parsed={"skills": ["python", "fastapi"], "years_experience": 2.0, "roles": ["Backend Engineer"], "preferred_locations": ["Remote"]},
                embedding=[0.01] * 384,
            )
        )
        db.commit()

        resp = run_agent_chat(db=db, user_id=u.id, message="What is my experience level?")
        assert resp.limited_mode is False
        assert "2 years" in resp.answer
        assert len(captured_messages) == 2
        replayed_assistant = next(m for m in captured_messages[1] if m.get("role") == "assistant")
        assert replayed_assistant["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig_token_abc"}}
