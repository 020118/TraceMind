from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mail import db
from proactive_v2.mcp_sources import (
    McpClientPool,
    acknowledge_events_async,
    fetch_alert_events_async,
    fetch_context_data_async,
)

ROOT = Path(__file__).resolve().parents[1]
NOW_MS = int(datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _message(message_id: str, subject: str, labels: list[str], snippet: str) -> dict:
    return {
        "id": message_id,
        "threadId": f"thread-{message_id}",
        "labelIds": labels,
        "snippet": snippet,
        "internalDate": str(NOW_MS),
        "payload": {
            "headers": [
                {"name": "From", "value": "finance@example.com"},
                {"name": "To", "value": "me@example.com"},
                {"name": "Subject", "value": subject},
            ]
        },
    }


@pytest.mark.asyncio
async def test_email_mcp_server_through_pool(tmp_path: Path) -> None:
    db_path = tmp_path / "email.db"
    db.initialize(db_path)
    db.upsert_email(
        db_path,
        message=_message(
            "m1",
            "Contract renewal",
            ["INBOX", "UNREAD", "IMPORTANT"],
            "Please review the contract renewal.",
        ),
        importance="high",
    )
    db.upsert_email(
        db_path,
        message=_message(
            "m2",
            "Weekly newsletter",
            ["INBOX"],
            "This week in tech.",
        ),
    )

    (tmp_path / "mcp_servers.json").write_text(
        json.dumps(
            {
                "servers": {
                    "email": {
                        "command": [sys.executable, "-m", "mail.mcp_server"],
                        "cwd": str(ROOT),
                        "env": {"EMAIL_DB": str(db_path)},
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
                        "server": "email",
                        "channel": "context",
                        "get_tool": "get_context",
                    },
                    {
                        "server": "email",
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
        assert context[0]["_source"] == "email"
        assert context[0]["unread"] == 1
        assert context[0]["important_unread"] == 1

        alerts = await fetch_alert_events_async(pool)
        assert alerts
        event_id = alerts[0]["event_id"]
        assert alerts[0]["ack_server"] == "email"

        results = await pool.call(
            "email", "search_items", {"query": "contract", "limit": 5}
        )
        assert results[0]["title"] == "Contract renewal"
        assert results[0]["attributes"]["is_unread"] is True

        await acknowledge_events_async(pool, [("email", event_id)])
        remaining = await fetch_alert_events_async(pool)
        assert event_id not in {event["event_id"] for event in remaining}
    finally:
        await pool.disconnect_all()
