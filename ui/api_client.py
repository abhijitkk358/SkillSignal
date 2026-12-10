"""HTTP client helpers for Streamlit UI with cold-start retry support."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

RETRYABLE_STATUS_CODES = {502, 503, 504}


def resolve_api_base_url(secrets: Any | None = None) -> str:
    """Resolve API_BASE_URL from Streamlit secrets first, then environment variables."""
    if secrets is not None:
        try:
            val = secrets["API_BASE_URL"]
            if val:
                return str(val).rstrip("/")
        except Exception:
            pass
    return os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def send_with_wakeup_retry(
    method: str,
    url: str,
    ignore_404: bool = False,
    timeout: float = 30.0,
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
    on_retry: Callable[[int, int], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> dict[str, Any]:
    """Send an HTTP request, retrying transient cold-start connection/gateway errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.request(method, url, **kwargs)
                if ignore_404 and resp.status_code == 404:
                    return {"_not_found": True}
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                    if on_retry is not None:
                        on_retry(attempt, max_attempts)
                    sleep_fn(backoff_seconds * attempt)
                    continue
                resp.raise_for_status()
                return resp.json()
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            if on_retry is not None:
                on_retry(attempt, max_attempts)
            sleep_fn(backoff_seconds * attempt)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected retry exit")
