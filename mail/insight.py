"""Deterministic email context and alert rules."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mail import db

_IMPORTANT_KEYWORDS = (
    "invoice",
    "receipt",
    "contract",
    "renewal",
    "deadline",
    "payment",
    "travel",
    "flight",
    "boarding",
    "发票",
    "合同",
    "续签",
    "截止",
    "付款",
    "行程",
    "航班",
)
_VIP_SENDERS = tuple(
    item.strip().lower()
    for item in os.environ.get("GMAIL_VIP_SENDERS", "").split(",")
    if item.strip()
)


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


def _labels(row: dict[str, Any]) -> list[str]:
    import json

    try:
        value = json.loads(str(row.get("labels_json") or "[]"))
    except json.JSONDecodeError:
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def _is_vip(from_addr: str) -> bool:
    lowered = (from_addr or "").lower()
    return any(vip in lowered for vip in _VIP_SENDERS)


def _matches_keyword(title: str, summary: str) -> bool:
    haystack = f"{title} {summary}".lower()
    return any(keyword in haystack for keyword in _IMPORTANT_KEYWORDS)


def compute_context(
    db_path: str | Path,
    *,
    user_id: str = db.DEFAULT_USER_ID,
    now: datetime | None = None,
) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    counts = db.unread_counts(db_path, user_id=user_id)
    recent = db.list_emails(db_path, user_id=user_id, limit=5)
    sync = db.get_sync_state(db_path, user_id=user_id)
    if not recent and not sync:
        return {
            "available": False,
            "source": "gmail",
            "as_of": current.isoformat(),
            "freshness_minutes": None,
            "reason": "no email data",
        }
    latest = recent[0] if recent else {}
    last_sync = _parse_time((sync or {}).get("last_sync_at"))
    freshness = (
        max(0, int((current - last_sync).total_seconds() // 60))
        if last_sync is not None
        else None
    )
    important_rows = [
        row
        for row in db.list_emails(
            db_path, user_id=user_id, limit=20, unread_only=True
        )
        if row.get("is_important")
    ][:3]
    return {
        "available": True,
        "source": "gmail",
        "as_of": str(latest.get("occurred_at") or current.isoformat()),
        "freshness_minutes": freshness,
        "sync_status": str((sync or {}).get("status") or "unknown"),
        "unread": counts["unread"],
        "important_unread": counts["important_unread"],
        "summary": (
            f"{counts['unread']} 封未读，其中 {counts['important_unread']} 封重要未读"
        ),
        "important_subjects": [
            str(row.get("title") or "") for row in important_rows
        ],
    }


def recompute_events(
    db_path: str | Path,
    *,
    user_id: str = db.DEFAULT_USER_ID,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    rows = db.list_emails(
        db_path, user_id=user_id, limit=100, unread_only=True
    )
    created = 0
    for row in rows:
        labels = {label.upper() for label in _labels(row)}
        if labels & {"SPAM", "TRASH"}:
            continue
        occurred = _parse_time(row.get("occurred_at"))
        if occurred is None:
            continue
        age_minutes = max(0, int((current - occurred).total_seconds() // 60))
        important = bool(row.get("is_important"))
        vip = _is_vip(str(row.get("from_addr") or ""))
        keyword = _matches_keyword(
            str(row.get("title") or ""), str(row.get("summary") or "")
        )
        if not (important or vip or keyword or age_minutes >= 24 * 60):
            continue
        if important or vip or keyword:
            severity = "high"
        else:
            severity = "medium"
        message_id = str(row.get("source_item_id") or "")
        if not message_id:
            continue
        subject = str(row.get("title") or "(无主题)")
        sender = str(row.get("from_addr") or "未知发件人")
        db.upsert_event(
            db_path,
            event_id=f"email:attention:{message_id}",
            user_id=user_id,
            severity=severity,
            title=f"需要处理：{subject}",
            summary=(
                f"来自 {sender}，已未读 {age_minutes // 60} 小时。"
                f"摘要：{str(row.get('summary') or '')[:160]}"
            ),
            occurred_at=str(row.get("occurred_at")),
            metrics={
                "unread": 1,
                "important": important,
                "vip": vip,
                "keyword": keyword,
                "age_minutes": age_minutes,
            },
            suggested_tone="简洁提醒，不要制造焦虑；不要复述完整邮件正文",
        )
        created += 1
        if created >= 20:
            break
    return db.list_unacked_events(db_path, user_id=user_id)


__all__ = ["compute_context", "recompute_events"]
