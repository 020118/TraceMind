"""Seed a deterministic synthetic health history for local development."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from health import db
from health.insight import compute_context, recompute_events

# Oldest -> newest. Designed so the latest values trip the demo rules.
_SLEEP = [7.2, 7.0, 6.8, 6.5, 6.2, 5.8, 5.9]
_HRV = [48.0, 46.0, 45.0, 44.0, 40.0, 36.0, 34.0]
_RESTING_HR = [54.0, 55.0, 55.0, 56.0, 58.0, 60.0, 61.0]
_STEPS = [7200, 6500, 8100, 5400, 3200, 1800, 2400]


def seed_demo(
    db_path: str | Path,
    *,
    days: int = 7,
    user_id: str = db.DEFAULT_USER_ID,
    now: datetime | None = None,
) -> dict:
    current = now or datetime.now(timezone.utc)
    days = max(1, min(int(days), 7))
    db.initialize(db_path)
    for index in range(days):
        offset = days - 1 - index
        occurred = (current - timedelta(days=offset)).replace(microsecond=0)
        date_key = occurred.date().isoformat()
        db.upsert_metric(
            db_path,
            user_id=user_id,
            metric_name="sleep_hours",
            value=_SLEEP[index],
            unit="hours",
            occurred_at=occurred.isoformat(),
            source_item_id=f"demo-sleep-{date_key}",
        )
        db.upsert_metric(
            db_path,
            user_id=user_id,
            metric_name="hrv_ms",
            value=_HRV[index],
            unit="ms",
            occurred_at=occurred.isoformat(),
            source_item_id=f"demo-hrv-{date_key}",
        )
        db.upsert_metric(
            db_path,
            user_id=user_id,
            metric_name="resting_hr",
            value=_RESTING_HR[index],
            unit="bpm",
            occurred_at=occurred.isoformat(),
            source_item_id=f"demo-rhr-{date_key}",
        )
        db.upsert_metric(
            db_path,
            user_id=user_id,
            metric_name="steps",
            value=_STEPS[index],
            unit="count",
            occurred_at=occurred.isoformat(),
            source_item_id=f"demo-steps-{date_key}",
        )
    events = recompute_events(db_path, user_id=user_id, now=current)
    return {
        "database": str(Path(db_path).expanduser().resolve()),
        "days": days,
        "context": compute_context(db_path, user_id=user_id, now=current),
        "events": events,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成健康 MCP 演示数据")
    parser.add_argument("--db", default=str(db.resolve_db_path(None)))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args(argv)
    result = seed_demo(Path(args.db), days=args.days)
    print(f"seeded {result['days']} days -> {result['database']}")
    print(f"context: {result['context']}")
    print(f"events: {[event['event_id'] for event in result['events']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
