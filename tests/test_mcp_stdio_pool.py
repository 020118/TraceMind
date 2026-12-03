from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from proactive_v2.mcp_sources import (
    McpClientPool,
    acknowledge_events_async,
    fetch_alert_events_async,
    fetch_context_data_async,
)


_FAKE_SERVER = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake-proactive")


@mcp.tool()
def get_context() -> list[dict]:
    return [{"available": True, "source": "fake", "sleep_hours": 7.5}]


@mcp.tool()
def get_proactive_events() -> list[dict]:
    return [
        {
            "kind": "alert",
            "event_id": "event-1",
            "title": "Test alert",
            "content": "Something happened",
            "severity": "low",
            "metrics": {"value": 1},
        }
    ]


@mcp.tool()
def ack_event(event_ids: list[str]) -> dict:
    return {"acked": event_ids}


if __name__ == "__main__":
    mcp.run()
'''


@pytest.mark.asyncio
async def test_pool_connects_standard_stdio_mcp_and_normalizes_events(
    tmp_path: Path,
) -> None:
    server_script = tmp_path / "fake_proactive_server.py"
    server_script.write_text(_FAKE_SERVER, encoding="utf-8")
    (tmp_path / "mcp_servers.json").write_text(
        json.dumps(
            {
                "servers": {
                    "fake": {
                        "command": [sys.executable, str(server_script)],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "proactive_sources.json").write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "server": "fake",
                        "channel": "context",
                        "get_tool": "get_context",
                    },
                    {
                        "server": "fake",
                        "channel": "alert",
                        "get_tool": "get_proactive_events",
                        "ack_tool": "ack_event",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    pool = McpClientPool(tmp_path)
    try:
        await pool.connect_all()

        context = await fetch_context_data_async(pool)
        assert context[0]["_source"] == "fake"
        assert context[0]["sleep_hours"] == 7.5

        alerts = await fetch_alert_events_async(pool)
        assert alerts[0]["ack_server"] == "fake"
        assert alerts[0]["event_id"] == "event-1"

        await acknowledge_events_async(pool, [("fake", "event-1")])
    finally:
        await pool.disconnect_all()
