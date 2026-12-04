"""Deterministic baselines and alert rules for the synthetic health demo."""

from __future__ import annotations

import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from health import db

BASELINE_DAYS = 28


def _parse_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _since(now: datetime, days: int = BASELINE_DAYS) -> str:
    return (now - timedelta(days=days)).isoformat()


def _values(rows: list[dict[str, Any]]) -> list[float]:
    # list_metrics returns DESC; reverse for chronological baseline calculations.
    return [float(row["value_num"]) for row in reversed(rows)]


def _baseline(values: list[float]) -> float | None:
    if not values:
        return None
    prior = values[:-1] if len(values) >= 3 else values
    return statistics.median(prior)


def compute_context(
    db_path: str | Path,
    *,
    user_id: str = db.DEFAULT_USER_ID,
    now: datetime | None = None,
) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    since = _since(current)
    sleep_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="sleep_hours", since=since
    )
    hrv_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="hrv_ms", since=since
    )
    rhr_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="resting_hr", since=since
    )
    step_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="steps", since=since
    )

    sleep_values = _values(sleep_rows)
    hrv_values = _values(hrv_rows)
    rhr_values = _values(rhr_rows)
    latest_sleep = sleep_values[-1] if sleep_values else None
    latest_hrv = hrv_values[-1] if hrv_values else None
    latest_rhr = rhr_values[-1] if rhr_values else None
    hrv_baseline = _baseline(hrv_values)
    rhr_baseline = _baseline(rhr_values)

    today = current.date().isoformat()
    steps_today = None
    for row in step_rows:
        if str(row.get("occurred_at", ""))[:10] == today:
            steps_today = float(row["value_num"])
            break

    all_rows = sleep_rows + hrv_rows + rhr_rows + step_rows
    if not all_rows:
        return {
            "available": False,
            "source": "health",
            "as_of": current.isoformat(),
            "freshness_minutes": None,
            "reason": "no health data",
        }

    latest_ingested = max(
        (_parse_time(row.get("ingested_at")) for row in all_rows),
        key=lambda item: item or datetime.min.replace(tzinfo=timezone.utc),
    )
    latest_occurred = max(
        (_parse_time(row.get("occurred_at")) for row in all_rows),
        key=lambda item: item or datetime.min.replace(tzinfo=timezone.utc),
    )
    freshness_minutes = None
    if latest_ingested is not None:
        freshness_minutes = max(
            0, int((current - latest_ingested).total_seconds() // 60)
        )

    recovery = "unknown"
    if latest_sleep is not None or latest_hrv is not None:
        low_hrv = (
            latest_hrv is not None
            and hrv_baseline is not None
            and latest_hrv < hrv_baseline * 0.8
        )
        short_sleep = latest_sleep is not None and latest_sleep < 6.0
        if low_hrv or short_sleep:
            recovery = "low"
        elif (
            latest_hrv is not None
            and hrv_baseline is not None
            and latest_hrv >= hrv_baseline
            and (latest_sleep is None or latest_sleep >= 7.0)
        ):
            recovery = "good"
        else:
            recovery = "moderate"

    return {
        "available": True,
        "source": "health",
        "as_of": latest_occurred.isoformat() if latest_occurred else current.isoformat(),
        "freshness_minutes": freshness_minutes,
        "sleep_hours": round(latest_sleep, 2) if latest_sleep is not None else None,
        "hrv_ms": round(latest_hrv, 2) if latest_hrv is not None else None,
        "hrv_baseline_28d": (
            round(hrv_baseline, 2) if hrv_baseline is not None else None
        ),
        "resting_hr": round(latest_rhr, 2) if latest_rhr is not None else None,
        "resting_hr_baseline_28d": (
            round(rhr_baseline, 2) if rhr_baseline is not None else None
        ),
        "steps_today": int(steps_today) if steps_today is not None else None,
        "recovery": recovery,
        "days_of_data": len(
            {
                str(row.get("occurred_at", ""))[:10]
                for row in all_rows
            }
        ),
    }


def _event_date(rows: list[dict[str, Any]], fallback: datetime) -> str:
    # list_metrics returns newest first.
    if rows:
        text = str(rows[0].get("occurred_at", ""))
        if len(text) >= 10:
            return text[:10]
    return fallback.date().isoformat()


def recompute_events(
    db_path: str | Path,
    *,
    user_id: str = db.DEFAULT_USER_ID,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    context = compute_context(db_path, user_id=user_id, now=current)
    if not context.get("available"):
        return []

    since = _since(current)
    hrv_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="hrv_ms", since=since
    )
    sleep_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="sleep_hours", since=since
    )
    rhr_rows = db.list_metrics(
        db_path, user_id=user_id, metric_name="resting_hr", since=since
    )

    hrv_values = _values(hrv_rows)
    sleep_values = _values(sleep_rows)
    rhr_values = _values(rhr_rows)
    hrv_baseline = _baseline(hrv_values)
    rhr_baseline = _baseline(rhr_values)

    if (
        len(hrv_values) >= 4
        and hrv_baseline is not None
        and hrv_values[-1] < hrv_baseline * 0.8
    ):
        date = _event_date(hrv_rows, current)
        db.upsert_event(
            db_path,
            event_id=f"health:hrv-low:{date}",
            user_id=user_id,
            severity="medium",
            title="HRV 连续多天低于基线",
            summary=(
                f"过去几天 HRV 比 28 天基线低约 "
                f"{round((1 - hrv_values[-1] / hrv_baseline) * 100)}%，"
                f"最新 {round(hrv_values[-1])} ms，基线 {round(hrv_baseline)} ms。"
            ),
            occurred_at=str(hrv_rows[0].get("occurred_at", current.isoformat())),
            metrics={
                "hrv_ms": round(hrv_values[-1]),
                "baseline_ms": round(hrv_baseline),
                "days": len(hrv_values),
            },
            suggested_tone="关心但不要制造焦虑，建议关注恢复而不是下结论",
        )

    if len(sleep_values) >= 4 and sleep_values[-1] < 6.0:
        date = _event_date(sleep_rows, current)
        severity = "high" if sleep_values[-1] < 5.5 else "medium"
        db.upsert_event(
            db_path,
            event_id=f"health:sleep-short:{date}",
            user_id=user_id,
            severity=severity,
            title="最近睡眠不足",
            summary=(
                f"最近一晚睡眠 {round(sleep_values[-1], 1)} 小时，"
                "低于 6 小时；可以提醒用户今晚优先补觉。"
            ),
            occurred_at=str(sleep_rows[0].get("occurred_at", current.isoformat())),
            metrics={
                "sleep_hours": round(sleep_values[-1], 1),
                "days": len(sleep_values),
            },
            suggested_tone="温和提醒，不要指责用户",
        )

    if (
        len(rhr_values) >= 4
        and rhr_baseline is not None
        and rhr_values[-1] > rhr_baseline + 10
    ):
        date = _event_date(rhr_rows, current)
        db.upsert_event(
            db_path,
            event_id=f"health:rhr-high:{date}",
            user_id=user_id,
            severity="medium",
            title="静息心率明显高于基线",
            summary=(
                f"最新静息心率 {round(rhr_values[-1])} bpm，"
                f"比基线 {round(rhr_baseline)} bpm 高约 "
                f"{round(rhr_values[-1] - rhr_baseline)} bpm。"
            ),
            occurred_at=str(rhr_rows[0].get("occurred_at", current.isoformat())),
            metrics={
                "resting_hr": round(rhr_values[-1]),
                "baseline_bpm": round(rhr_baseline),
            },
            suggested_tone="提醒关注休息，不要做医疗诊断",
        )

    return db.list_unacked_events(db_path, user_id=user_id)


__all__ = ["compute_context", "recompute_events"]
