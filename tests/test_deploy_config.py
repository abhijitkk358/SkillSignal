"""Tests for P13: production Dockerfile/render config, CORS middleware, and Streamlit wakeup retries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.config import clear_settings_cache
from app.db import reset_db_engine
from app.main import app
from ui.api_client import resolve_api_base_url, send_with_wakeup_retry


def test_dockerfile_and_render_yaml_production_hardening():
    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.13-slim" in dockerfile
    assert "USER app" in dockerfile
    assert "--reload" not in dockerfile
    assert "${PORT:-8000}" in dockerfile

    ci_wf = yaml.safe_load((root / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8"))
    setup_py = next(s for s in ci_wf["jobs"]["test"]["steps"] if s.get("uses", "").startswith("actions/setup-python"))
    assert str(setup_py["with"]["python-version"]) == "3.13"

    smoke = (root / "scripts" / "smoke_test.sh").read_text(encoding="utf-8")
    assert "X-Admin-Key" in smoke
    assert "/auth/guest" in smoke
    assert "Authorization: Bearer" in smoke

    ui_entry = (root / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "sys.path.insert(0, _ROOT_DIR)" in ui_entry
    assert ui_entry.index("sys.path.insert") < ui_entry.index("from ui.api_client import")

    render_cfg = yaml.safe_load((root / "render.yaml").read_text(encoding="utf-8"))
    svc = render_cfg["services"][0]
    assert svc["healthCheckPath"] == "/health"
    env_keys = {item["key"]: item for item in svc["envVars"]}
    for secret_key in ("DATABASE_URL", "ADMIN_API_KEY", "LLM_API_KEY", "EMBEDDING_API_KEY"):
        assert secret_key in env_keys
        assert env_keys[secret_key].get("sync") is False
    assert "LLM_BASE_URL" in env_keys
    assert "EMBEDDING_BASE_URL" in env_keys
    assert "CORS_ORIGINS" in env_keys


def test_cors_settings_and_headers(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_cors.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("CORS_ORIGINS", "https://skillsignal.streamlit.app")
    clear_settings_cache()
    reset_db_engine()

    with TestClient(app) as client:
        resp = client.get("/health", headers={"Origin": "https://skillsignal.streamlit.app"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" in resp.headers


def test_streamlit_api_base_url_and_wakeup_retries(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "https://env-api.example.com/")
    assert resolve_api_base_url(None) == "https://env-api.example.com"
    assert resolve_api_base_url({"API_BASE_URL": "https://secrets-api.example.com/"}) == "https://secrets-api.example.com"

    attempts = {"count": 0}
    retry_notices: list[int] = []

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def request(self, method, url, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.ConnectError("cold start")
            if attempts["count"] == 2:
                return SimpleNamespace(status_code=503, raise_for_status=lambda: None, json=lambda: {})
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"status": "ok"})

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    result = send_with_wakeup_retry(
        "GET",
        "https://api.example.com/health",
        max_attempts=3,
        backoff_seconds=0.0,
        on_retry=lambda a, _m: retry_notices.append(a),
        sleep_fn=lambda _s: None,
    )
    assert result == {"status": "ok"}
    assert attempts["count"] == 3
    assert retry_notices == [1, 2]

    # Exhausting retries raises cleanly
    attempts["count"] = 0

    class _DeadClient(_FakeClient):
        def request(self, method, url, **kwargs):
            raise httpx.ConnectError("still down")

    monkeypatch.setattr(httpx, "Client", _DeadClient)
    with pytest.raises(httpx.ConnectError):
        send_with_wakeup_retry("GET", "https://api.example.com/health", max_attempts=2, sleep_fn=lambda _s: None)
