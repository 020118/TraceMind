"""SQLite storage for the Gmail connector and email MCP server."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_USER_ID = "local"
DEFAULT_SOURCE = "gmail"


def resolve_db_path(path: str | Path | None = None) -> Path:
    raw = path or os.environ.get("EMAIL_DB") or "email.db"
    return Path(raw).expanduser().resolve()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(resolve_db_path(db_path)))
    conn.row_factory = sqlite3.Row
    return conn


def initialize(db_path: str | Path) -> None:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS email_items (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                source TEXT NOT NULL,
                source_item_id TEXT NOT NULL,
                thread_id TEXT,
                kind TEXT NOT NULL DEFAULT 'email',
                title TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                occurred_at TEXT,
                ingested_at TEXT NOT NULL,
                importance TEXT NOT NULL DEFAULT 'normal',
                content_hash TEXT NOT NULL DEFAULT '',
                from_addr TEXT,
                to_addrs_json TEXT NOT NULL DEFAULT '[]',
                is_unread INTEGER NOT NULL DEFAULT 0,
                is_important INTEGER NOT NULL DEFAULT 0,
                has_attachment INTEGER NOT NULL DEFAULT 0,
                labels_json TEXT NOT NULL DEFAULT '[]',
                snippet TEXT NOT NULL DEFAULT '',
                attributes_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(source, source_item_id)
            );

            CREATE INDEX IF NOT EXISTS idx_email_user_time
            ON email_items(user_id, occurred_at DESC);
            CREATE INDEX IF NOT EXISTS idx_email_user_unread
            ON email_items(user_id, is_unread, is_important, occurred_at DESC);

            CREATE TABLE IF NOT EXISTS email_bodies (
                item_id TEXT PRIMARY KEY,
                body_text TEXT NOT NULL DEFAULT '',
                body_html TEXT NOT NULL DEFAULT '',
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS derived_events (
                event_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                domain TEXT NOT NULL DEFAULT 'email',
                source TEXT NOT NULL,
                kind TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                suggested_tone TEXT NOT NULL DEFAULT '',
                acked_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_email_events_user_acked
            ON derived_events(user_id, kind, acked_at, occurred_at DESC);

            CREATE TABLE IF NOT EXISTS oauth_tokens (
                provider TEXT PRIMARY KEY,
                access_token TEXT NOT NULL,
                refresh_token TEXT NOT NULL DEFAULT '',
                expires_at TEXT NOT NULL,
                scopes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_state (
                source TEXT NOT NULL,
                user_id TEXT NOT NULL,
                cursor TEXT NOT NULL DEFAULT '',
                last_sync_at TEXT,
                status TEXT NOT NULL DEFAULT 'idle',
                PRIMARY KEY (source, user_id)
            );
            """
        )
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _labels(raw: Any) -> list[str]:
    try:
        value = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def _addresses(raw: Any) -> list[str]:
    try:
        value = json.loads(str(raw or "[]"))
    except json.JSONDecodeError:
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def to_envelope(row: dict[str, Any]) -> dict[str, Any]:
    labels = _labels(row.get("labels_json"))
    return {
        "id": str(row.get("id", "")),
        "domain": "email",
        "source": str(row.get("source", "gmail")),
        "kind": str(row.get("kind", "email")),
        "title": str(row.get("title", "")),
        "summary": str(row.get("summary", "")),
        "occurred_at": str(row.get("occurred_at", "")),
        "importance": str(row.get("importance", "normal")),
        "attributes": {
            "from": str(row.get("from_addr") or ""),
            "to": _addresses(row.get("to_addrs_json")),
            "thread_id": str(row.get("thread_id") or ""),
            "is_unread": bool(row.get("is_unread")),
            "is_important": bool(row.get("is_important")),
            "has_attachment": bool(row.get("has_attachment")),
            "labels": labels,
            "snippet": str(row.get("snippet", "")),
        },
    }


def upsert_email(
    db_path: str | Path,
    *,
    user_id: str = DEFAULT_USER_ID,
    source: str = DEFAULT_SOURCE,
    message: dict[str, Any],
    has_attachment: bool = False,
    importance: str = "normal",
    attributes: dict[str, Any] | None = None,
) -> str:
    initialize(db_path)
    message_id = str(message.get("id") or "")
    if not message_id:
        raise ValueError("message.id is required")
    item_id = f"email:{source}:{message_id}"
    labels = [str(label) for label in (message.get("labelIds") or [])]
    headers = {
        str(item.get("name", "")).lower(): str(item.get("value", ""))
        for item in (message.get("payload", {}).get("headers") or [])
        if isinstance(item, dict)
    }
    subject = headers.get("subject", "") or "(无主题)"
    snippet = str(message.get("snippet") or "")
    from_addr = headers.get("from", "")
    to_addr = headers.get("to", "")
    internal_ms = message.get("internalDate")
    if internal_ms:
        occurred = datetime.fromtimestamp(
            int(internal_ms) / 1000, tz=timezone.utc
        ).isoformat()
    else:
        occurred = _now()
    content_hash = hashlib.sha256(
        f"{subject}|{from_addr}|{snippet}|{occurred}".encode("utf-8")
    ).hexdigest()
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO email_items (
                id, user_id, source, source_item_id, thread_id, kind,
                title, summary, occurred_at, ingested_at, importance,
                content_hash, from_addr, to_addrs_json, is_unread,
                is_important, has_attachment, labels_json, snippet,
                attributes_json
            ) VALUES (?, ?, ?, ?, ?, 'email', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, source_item_id) DO UPDATE SET
                thread_id = excluded.thread_id,
                title = excluded.title,
                summary = excluded.summary,
                occurred_at = excluded.occurred_at,
                importance = excluded.importance,
                content_hash = excluded.content_hash,
                from_addr = excluded.from_addr,
                to_addrs_json = excluded.to_addrs_json,
                is_unread = excluded.is_unread,
                is_important = excluded.is_important,
                has_attachment = excluded.has_attachment,
                labels_json = excluded.labels_json,
                snippet = excluded.snippet,
                attributes_json = excluded.attributes_json
            """,
            (
                item_id,
                user_id,
                source,
                message_id,
                str(message.get("threadId") or ""),
                subject,
                snippet,
                occurred,
                _now(),
                importance,
                content_hash,
                from_addr,
                json.dumps([to_addr] if to_addr else [], ensure_ascii=False),
                1 if "UNREAD" in labels else 0,
                1 if "IMPORTANT" in labels else 0,
                1 if has_attachment else 0,
                json.dumps(labels, ensure_ascii=False),
                snippet,
                json.dumps(attributes or {}, ensure_ascii=False),
            ),
        )
    return item_id


def get_email(db_path: str | Path, item_id: str) -> dict[str, Any] | None:
    if not resolve_db_path(db_path).is_file():
        return None
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM email_items WHERE id = ?", (item_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def list_emails(
    db_path: str | Path,
    *,
    user_id: str = DEFAULT_USER_ID,
    limit: int = 20,
    unread_only: bool = False,
) -> list[dict[str, Any]]:
    if not resolve_db_path(db_path).is_file():
        return []
    clause = "AND is_unread = 1" if unread_only else ""
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM email_items
            WHERE user_id = ? {clause}
            ORDER BY occurred_at DESC
            LIMIT ?
            """,
            (user_id, max(1, int(limit))),
        ).fetchall()
    return [dict(row) for row in rows]


def search_emails(
    db_path: str | Path,
    query: str,
    *,
    user_id: str = DEFAULT_USER_ID,
    limit: int = 5,
) -> list[dict[str, Any]]:
    if not resolve_db_path(db_path).is_file():
        return []
    terms = [term for term in query.strip().split() if term]
    if not terms:
        return list_emails(db_path, user_id=user_id, limit=limit)
    clauses = []
    params: list[Any] = [user_id]
    for term in terms[:5]:
        like = f"%{term}%"
        clauses.append("(title LIKE ? OR summary LIKE ? OR from_addr LIKE ?)")
        params.extend([like, like, like])
    params.append(max(1, int(limit)))
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM email_items
            WHERE user_id = ? AND {' AND '.join(clauses)}
            ORDER BY occurred_at DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
    return [dict(row) for row in rows]


def unread_counts(db_path: str | Path, *, user_id: str = DEFAULT_USER_ID) -> dict[str, int]:
    if not resolve_db_path(db_path).is_file():
        return {"unread": 0, "important_unread": 0}
    with connect(db_path) as conn:
        unread = conn.execute(
            "SELECT COUNT(*) AS n FROM email_items WHERE user_id = ? AND is_unread = 1",
            (user_id,),
        ).fetchone()
        important = conn.execute(
            """
            SELECT COUNT(*) AS n FROM email_items
            WHERE user_id = ? AND is_unread = 1 AND is_important = 1
            """,
            (user_id,),
        ).fetchone()
    return {
        "unread": int(unread["n"] if unread else 0),
        "important_unread": int(important["n"] if important else 0),
    }


def upsert_event(
    db_path: str | Path,
    *,
    event_id: str,
    user_id: str = DEFAULT_USER_ID,
    source: str = DEFAULT_SOURCE,
    severity: str,
    title: str,
    summary: str,
    occurred_at: str,
    metrics: dict[str, Any] | None = None,
    suggested_tone: str = "",
) -> None:
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO derived_events (
                event_id, user_id, domain, source, kind, severity,
                title, summary, occurred_at, metrics_json,
                suggested_tone, acked_at, created_at
            ) VALUES (?, ?, 'email', ?, 'alert', ?, ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(event_id) DO UPDATE SET
                severity = excluded.severity,
                title = excluded.title,
                summary = excluded.summary,
                occurred_at = excluded.occurred_at,
                metrics_json = excluded.metrics_json,
                suggested_tone = excluded.suggested_tone
            """,
            (
                event_id,
                user_id,
                source,
                severity,
                title,
                summary,
                occurred_at,
                json.dumps(metrics or {}, ensure_ascii=False),
                suggested_tone,
                _now(),
            ),
        )


def list_unacked_events(
    db_path: str | Path, *, user_id: str = DEFAULT_USER_ID
) -> list[dict[str, Any]]:
    if not resolve_db_path(db_path).is_file():
        return []
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM derived_events
            WHERE user_id = ? AND kind = 'alert' AND acked_at IS NULL
            ORDER BY occurred_at DESC
            """,
            (user_id,),
        ).fetchall()
    events = []
    for row in rows:
        event = dict(row)
        try:
            event["metrics"] = json.loads(str(row["metrics_json"] or "{}"))
        except json.JSONDecodeError:
            event["metrics"] = {}
        events.append(event)
    return events


def ack_events(
    db_path: str | Path, event_ids: list[str], *, user_id: str = DEFAULT_USER_ID
) -> dict[str, Any]:
    if not resolve_db_path(db_path).is_file():
        return {"acked": [], "missing": list(event_ids)}
    now = _now()
    acked: list[str] = []
    missing: list[str] = []
    with connect(db_path) as conn:
        for event_id in event_ids:
            cursor = conn.execute(
                """
                UPDATE derived_events
                SET acked_at = COALESCE(acked_at, ?)
                WHERE event_id = ? AND user_id = ?
                """,
                (now, str(event_id), user_id),
            )
            if cursor.rowcount:
                acked.append(str(event_id))
            else:
                missing.append(str(event_id))
    return {"acked": acked, "missing": missing}


def save_oauth_token(
    db_path: str | Path,
    *,
    provider: str,
    access_token: str,
    refresh_token: str,
    expires_at: str,
    scopes: str = "",
) -> None:
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO oauth_tokens (
                provider, access_token, refresh_token, expires_at, scopes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider) DO UPDATE SET
                access_token = excluded.access_token,
                refresh_token = excluded.refresh_token,
                expires_at = excluded.expires_at,
                scopes = excluded.scopes,
                updated_at = excluded.updated_at
            """,
            (provider, access_token, refresh_token, expires_at, scopes, _now()),
        )


def load_oauth_token(db_path: str | Path, provider: str) -> dict[str, Any] | None:
    if not resolve_db_path(db_path).is_file():
        return None
    try:
        with connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM oauth_tokens WHERE provider = ?", (provider,)
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return dict(row) if row is not None else None


def update_sync_state(
    db_path: str | Path,
    *,
    source: str,
    user_id: str = DEFAULT_USER_ID,
    cursor: str = "",
    last_sync_at: str | None = None,
    status: str = "idle",
) -> None:
    initialize(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sync_state (source, user_id, cursor, last_sync_at, status)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source, user_id) DO UPDATE SET
                cursor = CASE
                    WHEN excluded.cursor != '' THEN excluded.cursor
                    ELSE sync_state.cursor
                END,
                last_sync_at = excluded.last_sync_at,
                status = excluded.status
            """,
            (source, user_id, cursor, last_sync_at or _now(), status),
        )


def get_sync_state(
    db_path: str | Path, *, source: str = DEFAULT_SOURCE, user_id: str = DEFAULT_USER_ID
) -> dict[str, Any] | None:
    if not resolve_db_path(db_path).is_file():
        return None
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sync_state WHERE source = ? AND user_id = ?",
            (source, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


__all__ = [
    "ack_events",
    "get_email",
    "get_sync_state",
    "initialize",
    "list_emails",
    "list_unacked_events",
    "load_oauth_token",
    "resolve_db_path",
    "save_oauth_token",
    "search_emails",
    "to_envelope",
    "unread_counts",
    "update_sync_state",
    "upsert_email",
    "upsert_event",
]
