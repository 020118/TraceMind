"""High-concurrency LLM resilience layer: bounded pool, circuit breaker, single-flight cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict, deque
from typing import Any

from agent.provider import ContentSafetyError, ContextLengthError, LLMResponse

logger = logging.getLogger(__name__)


class CircuitOpenError(RuntimeError):
    """Raised when an upstream LLM provider circuit breaker is open and no fallback exists."""


class AdaptiveCircuitBreaker:
    """Three-state circuit breaker (closed -> open -> half_open -> closed)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_seconds = max(0.05, float(recovery_timeout_seconds))
        self._state = "closed"
        self._consecutive_failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        if self._state == "open":
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_seconds:
                self._state = "half_open"
        return self._state

    def allow_request(self) -> bool:
        return self.state in {"closed", "half_open"}

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._state = "closed"

    def record_failure(self, exc: Exception) -> None:
        # Input/policy errors are caller issues, not provider outages.
        if isinstance(exc, (ContentSafetyError, ContextLengthError, asyncio.CancelledError)):
            return
        self._consecutive_failures += 1
        if self._state == "half_open" or self._consecutive_failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = time.monotonic()
            logger.warning(
                "LLM circuit breaker tripped OPEN after %d failures (recovery in %.1fs)",
                self._consecutive_failures,
                self.recovery_timeout_seconds,
            )


class SingleFlightTTLCache:
    """Bounded LRU+TTL cache with in-flight request coalescing (single-flight)."""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: float = 120.0) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = max(0.1, float(ttl_seconds))
        self._store: OrderedDict[str, tuple[float, LLMResponse]] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[LLMResponse]] = {}
        self.cache_hits = 0
        self.coalesced_hits = 0

    def get(self, key: str) -> LLMResponse | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        self.cache_hits += 1
        return value

    def set(self, key: str, value: LLMResponse) -> None:
        self._store[key] = (time.monotonic() + self._ttl_seconds, value)
        self._store.move_to_end(key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    async def get_or_run(
        self,
        key: str,
        coro_factory: Any,
    ) -> LLMResponse:
        cached = self.get(key)
        if cached is not None:
            return cached

        existing = self._inflight.get(key)
        if existing is not None:
            self.coalesced_hits += 1
            return await asyncio.shield(existing)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[LLMResponse] = loop.create_future()
        self._inflight[key] = future
        try:
            result = await coro_factory()
            self.set(key, result)
            if not future.done():
                future.set_result(result)
            return result
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)

    @property
    def size(self) -> int:
        return len(self._store)


def _make_cache_key(
    *,
    messages: list[dict[str, Any]],
    model: str | None,
    max_tokens: int | None,
    disable_thinking: bool,
) -> str:
    payload = json.dumps(
        {
            "m": model or "",
            "mt": max_tokens,
            "dt": bool(disable_thinking),
            "msgs": messages,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResilientLLMProvider:
    """High-concurrency decorator adding semaphore pool, circuit breaker, failover & cache."""

    def __init__(
        self,
        primary: Any,
        *,
        fallback: Any = None,
        fallback_model: str | None = None,
        max_concurrency: int = 12,
        queue_timeout_seconds: float = 20.0,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        cache_ttl_seconds: float = 120.0,
        cache_max_entries: int = 256,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._fallback_model = fallback_model
        self._max_concurrency = max(1, int(max_concurrency))
        self._queue_timeout = max(0.05, float(queue_timeout_seconds))
        self._sem = asyncio.Semaphore(self._max_concurrency)
        self.breaker = AdaptiveCircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout_seconds=recovery_timeout_seconds,
        )
        self.cache = SingleFlightTTLCache(
            max_entries=cache_max_entries,
            ttl_seconds=cache_ttl_seconds,
        )
        self._total_requests = 0
        self._in_flight = 0
        self._peak_in_flight = 0
        self._fallback_calls = 0
        self._latencies_ms: deque[float] = deque(maxlen=200)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        disable_thinking: bool = False,
        extra_body: dict[str, Any] | None = None,
        on_content_delta: Any = None,
        on_reasoning_delta: Any = None,
        cacheable: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        self._total_requests += 1
        can_cache = bool(
            cacheable
            and not tools
            and on_content_delta is None
            and on_reasoning_delta is None
        )

        async def _execute() -> LLMResponse:
            return await self._dispatch_with_pool(
                messages=messages,
                tools=tools,
                model=model,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
                disable_thinking=disable_thinking,
                extra_body=extra_body,
                on_content_delta=on_content_delta,
                on_reasoning_delta=on_reasoning_delta,
                **kwargs,
            )

        if can_cache:
            key = _make_cache_key(
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                disable_thinking=disable_thinking,
            )
            return await self.cache.get_or_run(key, _execute)
        return await _execute()

    async def _dispatch_with_pool(self, **call_kwargs: Any) -> LLMResponse:
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self._queue_timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"LLM 并发队列繁忙（上限 {self._max_concurrency}），等待超过 {self._queue_timeout:.1f}s"
            ) from exc

        self._in_flight += 1
        self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
        started = time.perf_counter()
        try:
            if not self.breaker.allow_request():
                if self._fallback is not None:
                    self._fallback_calls += 1
                    fb_kwargs = dict(call_kwargs)
                    if self._fallback_model:
                        fb_kwargs["model"] = self._fallback_model
                    return await self._fallback.chat(**fb_kwargs)
                raise CircuitOpenError("上游主模型熔断保护开启中，请稍后重试。")

            try:
                response = await self._primary.chat(**call_kwargs)
                self.breaker.record_success()
                return response
            except Exception as exc:
                self.breaker.record_failure(exc)
                if (
                    self._fallback is not None
                    and not isinstance(exc, (ContentSafetyError, ContextLengthError))
                    and self.breaker.state == "open"
                ):
                    self._fallback_calls += 1
                    fb_kwargs = dict(call_kwargs)
                    if self._fallback_model:
                        fb_kwargs["model"] = self._fallback_model
                    return await self._fallback.chat(**fb_kwargs)
                raise
        finally:
            self._latencies_ms.append((time.perf_counter() - started) * 1000.0)
            self._in_flight -= 1
            self._sem.release()

    def metrics(self) -> dict[str, Any]:
        samples = sorted(self._latencies_ms)
        avg_ms = round(sum(samples) / len(samples), 2) if samples else 0.0
        p95_idx = min(len(samples) - 1, int(len(samples) * 0.95)) if samples else 0
        p95_ms = round(samples[p95_idx], 2) if samples else 0.0
        return {
            "max_concurrency": self._max_concurrency,
            "in_flight": self._in_flight,
            "peak_in_flight": self._peak_in_flight,
            "total_requests": self._total_requests,
            "circuit_state": self.breaker.state,
            "fallback_calls": self._fallback_calls,
            "cache_entries": self.cache.size,
            "cache_hits": self.cache.cache_hits,
            "coalesced_hits": self.cache.coalesced_hits,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
        }
