"""Tests for rate limiter — sliding window logic, rate enforcement."""
import time
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api.rate_limiter import RateLimiter, RateLimitMiddleware


class TestRateLimiter:
    def test_allows_requests_within_limit(self):
        limiter = RateLimiter(requests_per_minute=10)
        for _ in range(10):
            assert limiter.is_allowed("client-1")
            limiter.hit("client-1")

    def test_blocks_requests_over_limit(self):
        limiter = RateLimiter(requests_per_minute=3)
        for _ in range(3):
            assert limiter.is_allowed("client-1")
            limiter.hit("client-1")
        assert not limiter.is_allowed("client-1")

    def test_independent_clients(self):
        limiter = RateLimiter(requests_per_minute=2)
        # Fill client-1
        for _ in range(2):
            limiter.hit("client-1")
        # Client-2 should still be allowed
        assert limiter.is_allowed("client-2")
        limiter.hit("client-2")
        assert limiter.is_allowed("client-2")
        limiter.hit("client-2")
        assert not limiter.is_allowed("client-2")

    def test_window_expires_old_hits(self):
        limiter = RateLimiter(requests_per_minute=60)
        # Simulate hit 61 seconds ago by directly manipulating internal state
        old_time = time.monotonic() - 61
        limiter._clients["test-client"] = [old_time]
        # Should be allowed since the old hit is outside the window
        assert limiter.is_allowed("test-client")

    def test_tracked_clients_count(self):
        limiter = RateLimiter(requests_per_minute=10)
        limiter.hit("a")
        limiter.hit("b")
        limiter.hit("a")
        assert limiter.tracked_clients == 2

    def test_clean_removes_expired_entries(self):
        limiter = RateLimiter(requests_per_minute=60)
        old = time.monotonic() - 61
        limiter._clients["stale"] = [old]
        limiter._clients["fresh"] = [time.monotonic()]
        limiter.is_allowed("stale")  # triggers clean
        # Stale entries are filtered out (list becomes empty)
        assert limiter._clients["stale"] == []
        assert len(limiter._clients["fresh"]) == 1


class TestRateLimitMiddleware:
    def test_returns_429_with_retry_after_header(self):
        app = FastAPI()

        @app.get("/")
        def root():
            return {"ok": True}

        app.add_middleware(RateLimitMiddleware, requests_per_minute=1)
        client = TestClient(app)

        assert client.get("/").status_code == 200
        response = client.get("/")
        assert response.status_code == 429
        assert response.headers["retry-after"] == "60"
