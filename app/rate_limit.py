"""In-memory per-IP sliding-window rate limiting for public endpoints."""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from app.config import settings


class RateLimiter:
    """Sliding-window request counter keyed by client identifier (usually IP)."""

    def __init__(self, window_seconds: int | None = None) -> None:
        self.window_seconds = window_seconds or settings.rate_limit_window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, max_requests: int) -> int:
        """Record a hit for key. Returns 0 if allowed, else seconds until retry."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            timestamps = self._hits.setdefault(key, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            # Bound memory if many distinct IPs hit the server over time.
            if len(self._hits) > 1000:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for stale_key in stale:
                    del self._hits[stale_key]

            if len(timestamps) >= max_requests:
                return max(1, math.ceil(timestamps[0] + self.window_seconds - now))

            timestamps.append(now)
            return 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def client_ip(request: Request, trust_proxy: bool = False) -> str:
    """Resolve the caller IP.

    X-Forwarded-For / X-Real-IP are only honored when rate_limit_trust_proxy=True,
    i.e. the app sits behind a trusted reverse proxy that overwrites those headers.
    Otherwise a client could spoof them to bypass the limit.
    """
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            candidate = forwarded.split(",")[0].strip()
            if candidate:
                return candidate
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(request: Request, limiter: RateLimiter, max_requests: int) -> None:
    if not settings.rate_limit_enabled:
        return
    key = client_ip(request, settings.rate_limit_trust_proxy)
    retry_after = limiter.check(key, max_requests)
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests. Please try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
