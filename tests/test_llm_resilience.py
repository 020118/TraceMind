from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent.llm.resilience import ResilientLLMProvider
from agent.provider import ContextLengthError, LLMResponse
from api.app import create_app


@pytest.mark.asyncio
async def test_concurrency_pool_caps_in_flight_requests():
    in_flight = 0
    max_seen = 0

    class _SlowProvider:
        async def chat(self, **_kwargs: Any) -> LLMResponse:
            nonlocal in_flight, max_seen
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return LLMResponse(content="ok")

    resilient = ResilientLLMProvider(_SlowProvider(), max_concurrency=3)
    results = await asyncio.gather(
        *(
            resilient.chat(messages=[{"role": "user", "content": f"q{i}"}])
            for i in range(8)
        )
    )
    assert len(results) == 8
    assert max_seen == 3
    m = resilient.metrics()
    assert m["peak_in_flight"] == 3
    assert m["in_flight"] == 0
    assert m["total_requests"] == 8
    assert m["p95_latency_ms"] >= 40.0


@pytest.mark.asyncio
async def test_single_flight_coalescing_and_ttl_cache():
    upstream_calls = 0

    class _CountingProvider:
        async def chat(self, **_kwargs: Any) -> LLMResponse:
            nonlocal upstream_calls
            upstream_calls += 1
            await asyncio.sleep(0.06)
            return LLMResponse(content="deterministic-answer")

    resilient = ResilientLLMProvider(_CountingProvider(), cache_ttl_seconds=10.0)
    msgs = [{"role": "user", "content": "what is 2+2?"}]

    # 5 simultaneous identical cacheable requests -> only 1 upstream call!
    batch = await asyncio.gather(
        *(resilient.chat(messages=msgs, model="m", cacheable=True) for _ in range(5))
    )
    assert upstream_calls == 1
    assert all(r.content == "deterministic-answer" for r in batch)
    assert resilient.metrics()["coalesced_hits"] == 4

    # Subsequent request hits TTL cache directly.
    again = await resilient.chat(messages=msgs, model="m", cacheable=True)
    assert again.content == "deterministic-answer"
    assert upstream_calls == 1
    assert resilient.metrics()["cache_hits"] == 1


@pytest.mark.asyncio
async def test_circuit_breaker_failover_and_recovery():
    should_fail = True

    class _FlakyPrimary:
        async def chat(self, **_kwargs: Any) -> LLMResponse:
            if should_fail:
                raise RuntimeError("503 upstream overloaded")
            return LLMResponse(content="primary-recovered")

    class _Fallback:
        async def chat(self, **kwargs: Any) -> LLMResponse:
            return LLMResponse(content=f"fallback:{kwargs.get('model')}")

    resilient = ResilientLLMProvider(
        _FlakyPrimary(),
        fallback=_Fallback(),
        fallback_model="fast-m",
        failure_threshold=2,
        recovery_timeout_seconds=0.1,
    )

    # 1st failure does not trip breaker yet
    with pytest.raises(RuntimeError):
        await resilient.chat(messages=[{"role": "user", "content": "1"}])
    assert resilient.breaker.state == "closed"

    # 2nd failure trips breaker OPEN and immediately fails over to fallback!
    r2 = await resilient.chat(messages=[{"role": "user", "content": "2"}])
    assert r2.content == "fallback:fast-m"
    assert resilient.breaker.state == "open"

    # While OPEN, requests go straight to fallback without hitting primary
    r3 = await resilient.chat(messages=[{"role": "user", "content": "3"}])
    assert r3.content == "fallback:fast-m"
    assert resilient.metrics()["fallback_calls"] == 2

    # Wait for recovery_timeout -> half_open -> primary succeeds -> CLOSED!
    should_fail = False
    await asyncio.sleep(0.12)
    r4 = await resilient.chat(messages=[{"role": "user", "content": "4"}])
    assert r4.content == "primary-recovered"
    assert resilient.breaker.state == "closed"


@pytest.mark.asyncio
async def test_input_errors_do_not_trip_circuit_breaker():
    class _InputErrorProvider:
        async def chat(self, **_kwargs: Any) -> LLMResponse:
            raise ContextLengthError("too long")

    resilient = ResilientLLMProvider(_InputErrorProvider(), failure_threshold=1)
    with pytest.raises(ContextLengthError):
        await resilient.chat(messages=[{"role": "user", "content": "huge"}])
    assert resilient.breaker.state == "closed"


def test_runtime_metrics_endpoint(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")

    class _OkProvider:
        async def chat(self, **_kwargs: Any) -> LLMResponse:
            return LLMResponse(content="ok")

    resilient = ResilientLLMProvider(_OkProvider(), max_concurrency=6)

    class _DummyRuntime:
        ready = True
        llm_resilience = resilient

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self) -> dict[str, Any]:
            return {"ready": True}

    app = create_app(runtime_factory=_DummyRuntime)
    with TestClient(app) as client:
        res = client.get("/v1/metrics/runtime", headers={"X-API-Key": "k"})
        assert res.status_code == 200
        data = res.json()
        assert data["llm"]["max_concurrency"] == 6
        assert data["llm"]["circuit_state"] == "closed"
