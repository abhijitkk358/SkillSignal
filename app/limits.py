"""In-memory sliding-window rate limiter and daily UTC LLM call budget."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_seconds: int = 3600) -> None:
        if limit <= 0:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded.",
                headers={"Retry-After": str(window_seconds)},
            )
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            dq = self._events[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(math.ceil(dq[0] + window_seconds - now)))
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded.",
                    headers={"Retry-After": str(retry_after)},
                )
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


class DailyLLMBudget:
    """Thread-safe UTC daily global counter for outbound LLM calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day: str = self._today_utc()
        self._count: int = 0

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _rollover_if_needed(self) -> None:
        today = self._today_utc()
        if today != self._day:
            self._day = today
            self._count = 0

    def is_exhausted(self, max_calls: int) -> bool:
        with self._lock:
            self._rollover_if_needed()
            return self._count >= max_calls

    def consume(self, max_calls: int) -> bool:
        """Attempt to consume 1 LLM call from today's budget; return False if exhausted."""
        with self._lock:
            self._rollover_if_needed()
            if self._count >= max_calls:
                return False
            self._count += 1
            return True

    def current_count(self) -> int:
        with self._lock:
            self._rollover_if_needed()
            return self._count

    def reset(self) -> None:
        with self._lock:
            self._day = self._today_utc()
            self._count = 0


rate_limiter = SlidingWindowLimiter()
llm_budget = DailyLLMBudget()


def reset_limits() -> None:
    """Reset rate-limiter windows and daily LLM call counter (useful in tests)."""
    rate_limiter.reset()
    llm_budget.reset()


def check_guest_rate_limit(ip: str, limit_per_hour: int) -> None:
    """Enforce per-IP rate limit for guest authentication."""
    rate_limiter.check(f"guest:{ip or 'unknown'}", limit_per_hour)
