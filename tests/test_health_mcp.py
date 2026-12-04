from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from health import db
from health.insight import compute_context, recompute_events
from health.seed import seed_demo
from proactive_v2.gateway import DataGateway
from proactive_v2.mcp_sources import (
    McpClientPool,
    acknowledge_events_async,
    fetch_alert_events_async,
    fetch_context_data_async,
)
from proactive_v2.modules_source import McpGatewaySource

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)


def test_seed_context_and_ack_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "health.db"
    result = seed_demo(db_path, now=NOW)

    context = result["context"]
    assert context["available"] is True
    assert context["sleep_hours"] == 5.9
    assert context["hrv_ms"] == 34.0
    assert context["hrv_baseline_28d"] == 44.5
    assert context["recovery"] == "low"

    event_ids = {event["event_id"] for event in result["events"]}
    assert "health:hrv-low:2026-12-04" in event_ids
    assert "health:sleep-short:2026-12-04" in event_ids

    acked = db.ack_events(db_path, sorted(event_ids))
    assert set(acked["acked"]) == event_ids
    assert db.list_unacked_events(db_path) == []

    # Recomputing rules must not clear the ack state.
    assert recompute_events(db_path, now=NOW) == []


def test_missing_database_reports_unavailable(tmp_path: Path) -> None:
    context = compute_context(tmp_path / "missing.db", now=NOW)
    assert context["available"] is False
    assert context["reason"] == "no health data"


@pytest.mark.asyncio
async def test_health_mcp_server_through_pool(tmp_path: Path) -> None:
    db_path = tmp_path / "health.db"
    seed_demo(db_path, now=NOW)

    (tmp_path / "mcp_servers.json").write_text(
        json.dumps(
            {
                "servers": {
                    "health": {
                        "command": [sys.executable, "-m", "health.mcp_server"],
                        "cwd": str(ROOT),
                        "env": {"HEALTH_DB": str(db_path)},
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
                        "server": "health",
                        "channel": "context",
                        "get_tool": "get_context",
                    },
                    {
                        "server": "health",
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
        assert context[0]["_source"] == "health"
        assert context[0]["sleep_hours"] == 5.9

        alerts = await fetch_alert_events_async(pool)
        assert alerts
        assert {event["kind"] for event in alerts} == {"alert"}
        assert {event["ack_server"] for event in alerts} == {"health"}

        first_event_id = alerts[0]["event_id"]
        await acknowledge_events_async(pool, [("health", first_event_id)])
        remaining = await fetch_alert_events_async(pool)
        assert first_event_id not in {event["event_id"] for event in remaining}

        series = await pool.call(
            "health",
            "get_metric_series",
            {"metric_name": "hrv_ms", "days": 7},
        )
        assert len(series) == 7
        assert series[0]["metric"] == "hrv_ms"

        source = McpGatewaySource(pool, content_limit=5)
        deps = source.build_gateway_deps(web_fetch_tool=None, max_chars=1_000)
        gateway = DataGateway(
            alert_fn=deps.alert_fn,
            feed_fn=deps.feed_fn,
            context_fn=deps.context_fn,
            web_fetch_tool=None,
            max_chars=1_000,
            content_limit=5,
        )
        snapshot = await gateway.run()
        assert snapshot.context[0]["sleep_hours"] == 5.9
        assert snapshot.alerts
        assert snapshot.content_meta == []
    finally:
        await pool.disconnect_all()
