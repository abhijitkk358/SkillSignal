"""Tests for the 4-tool agent, persistent user memory, groundedness, and eval suite."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import clear_settings_cache
from app.db import get_session_factory, init_db, reset_db_engine
from app.main import app
from evals.run_evals import run_eval_suite
from ingestion.run import run_ingestion
from ingestion.sources import FetchResult, JobSource, RawJob


def test_agent_memory_one_skill_away_and_groundedness(tmp_path: Path):
    db_file = tmp_path / "test_agent.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_PROVIDER"] = "local"
    os.environ["EMBEDDING_DIM"] = "384"
    clear_settings_cache()
    reset_db_engine()
    init_db()

    jobs = [
        RawJob(
            source="greenhouse:stripe",
            external_id="201",
            title="Remote Python API Engineer",
            company="Stripe",
            location="Remote",
            remote=True,
            description="Requires Python, FastAPI, PostgreSQL, Docker, Kubernetes.",
            url="https://example.com/201",
        ),
        RawJob(
            source="lever:plaid",
            external_id="202",
            title="On-site Python Engineer",
            company="Plaid",
            location="New York, NY",
            remote=False,
            description="Requires Python, FastAPI, PostgreSQL, Docker.",
            url="https://example.com/202",
        ),
    ]

    class _Stub(JobSource):
        source_name = "stub"

        def fetch(self):
            return FetchResult(jobs=jobs, ok=True)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        run_ingestion(db, sources=[_Stub()], use_llm=False)

    with TestClient(app) as client:
        auth = client.post("/auth/guest", json={"name": "AgentTester"})
        assert auth.status_code == 200
        headers = {"Authorization": f"Bearer {auth.json()['access_token']}"}

        client.post(
            "/resume",
            headers=headers,
            data={
                "raw_text": "Python engineer skilled in Python, FastAPI, PostgreSQL, Docker.",
            },
        )

        # Turn 1: user asks for remote Python roles one skill away
        r1 = client.post(
            "/chat",
            headers=headers,
            json={"message": "remote Python roles I'm one skill away from"},
        ).json()
        assert "kubernetes" in r1["answer"].lower()
        assert "https://example.com/201" in r1["answer"]
        assert "https://example.com/202" not in r1["answer"]

        # Turn 2: user states preference "remote only"
        r2 = client.post("/chat", headers=headers, json={"message": "remote only"}).json()
        assert r2["memory"].get("remote_only") is True

        # Turn 3 (new session, empty history): agent remembers remote_only=True
        r3 = client.post(
            "/chat",
            headers=headers,
            json={"message": "Match my resume against Python jobs", "history": []},
        ).json()
        assert r3["memory"].get("remote_only") is True
        assert "https://example.com/202" not in r3["answer"]

        # Turn 4: resume questions use get_my_resume rather than returning a job list
        r4 = client.post("/chat", headers=headers, json={"message": "What is my experience level?"}).json()
        assert r4["tool_calls"][0]["tool"] == "get_my_resume"
        assert "python" in r4["answer"].lower()
        assert "https://example.com/" not in r4["answer"]

        # Turn 5: greetings reply without spurious search_jobs
        r5 = client.post("/chat", headers=headers, json={"message": "hello"}).json()
        assert r5["tool_calls"] == []
        assert "resume" in r5["answer"].lower()

        # ToolCallTrace arguments must never expose internal user_id
        for trace in r2["tool_calls"] + r3["tool_calls"] + r4["tool_calls"]:
            assert "user_id" not in trace.get("arguments", {})


def test_groundedness_eval_direct_script_invocation():
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "LLM_PROVIDER": "mock", "LLM_API_KEY": ""}
    proc = subprocess.run(
        [sys.executable, str(root / "evals" / "groundedness_eval.py")],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert "SKIPPED:" in proc.stdout


def test_eval_suite_runs_cleanly():
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_PROVIDER"] = "local"
    os.environ["EMBEDDING_DIM"] = "384"
    clear_settings_cache()

    results = run_eval_suite()
    assert results["hybrid"]["recall@10"] >= results["vector_only"]["recall@10"]
    assert results["hybrid"]["recall@10"] >= 0.8
    assert results["hybrid_personalised"]["ndcg@10"] >= 0.8
    assert results["groundedness"]["rate"] == 1.0
