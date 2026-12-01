from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient

from agent.bus.events import OutboundMessage
from api.app import create_app


class _SlowStreamApiChannel:
    async def request_stream(self, **kwargs: Any):
        session_id = kwargs.get("session_id", "s1")
        yield "req-slow", {"type": "turn_started"}
        # Simulate a slow deep-thinking or multi-agent pause
        await asyncio.sleep(0.18)
        yield "req-slow", {"type": "answer_delta", "delta": "流式结果完整到达"}
        yield (
            "req-slow",
            {
                "type": "turn_finished",
                "outbound": OutboundMessage(
                    channel="api",
                    chat_id=session_id,
                    content="流式结果完整到达",
                ),
            },
        )


class _SlowRuntime:
    ready = True
    api_channel = _SlowStreamApiChannel()

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {"ready": True}


def test_chat_stream_emits_keepalive_pings_without_dropping_events(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")
    monkeypatch.setenv("AGENT_STREAM_HEARTBEAT_SECONDS", "0.05")

    app = create_app(runtime_factory=_SlowRuntime)
    with TestClient(app) as client:
        res = client.post(
            "/v1/chat/stream",
            headers={"X-API-Key": "k"},
            json={"session_id": "s-keepalive", "message": "slow task"},
        )
        assert res.status_code == 200
        events = [json.loads(line) for line in res.text.strip().splitlines() if line.strip()]
        types = [e["type"] for e in events]

        assert "turn_started" in types
        assert types.count("ping") >= 2
        assert "answer_delta" in types
        assert types[-1] == "turn_finished"
        assert events[-1]["response"]["answer"] == "流式结果完整到达"
