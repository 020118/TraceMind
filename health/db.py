"""SQLite storage for the synthetic health MCP demo.

The schema is intentionally small and normalized: numeric metrics live in
typed columns, while vendor-specific extras would go into ``attributes_json``.
A real connector can write the same tables after OAuth sync.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_USER_ID = "local"
DEFAULT_SOURCE = "synthetic-health"


def resolve_db_path(path: str | Path | None = None) -> Path:
    raw = path or os.environ.get("HEALTH_DB") or "health.db"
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
            CREATE TABLE IF NOT EXISTS health_metrics (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                source TEXT NOT NULL,
                source_item_id TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                value_num REAL NOT NULL,
                unit TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                window_start TEXT,
                window_end TEXT,
                ingested_at TEXT NOT NULL,
                attributes_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_health_metrics_user_metric_time
            ON health_metrics(user_id, metric_name, occurred_at DESC);

            CREATE TABLE IF NOT EXISTS derived_events (
                event_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                domain TEXT NOT NULL DEFAULT 'health',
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

            CREATE INDEX IF NOT EXISTS idx_derived_events_user_acked
            ON derived_events(user_id, kind, acked_at, occurred_at DESC);

            CREATE TABLE IF NOT EXISTS sync_state (
                source TEXT NOT NULL,
                user_id TEXT NOT NULL,
                cursor TEXT NOT NULL DEFAULT '',
                last_sync_at TEXT,
                status TEXT NOT NULL DEFAULT 'idle',
                PRIMARY KEY (source, user_id)
            );

            CREATE TABLE IF NOT EXISTS oauth_tokens (
                provider TEXT PRIMARY KEY,
                access_token TEXT NOT NULL,
                refresh_token TEXT NOT NULL DEFAULT '',
                expires_at TEXT NOT NULL,
                scopes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            """
        )
    try:
        path.chmod(0o600)
    except OSError:
        pass


def metric_id(source: str, metric_name: str, occurred_at: str) -> str:
    digest = hashlib.sha256(
        f"{source}|{metric_name}|{occurred_at}".encode("utf-8")
    ).hexdigest()[:16]
    return f"health:{source}:{metric_name}:{digest}"


def upsert_metric(
    db_path: str | Path,
    *,
    user_id: str = DEFAULT_USER_ID,
    source: str = DEFAULT_SOURCE,
    metric_name: str,
    value: float,
    unit: str,
    occurred_at: str,
    source_item_id: str = "",
    window_start: str | None = None,
    window_end: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> str:
    initialize(db_path)
    metric = metric_id(source, metric_name, occurred_at)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO health_metrics (
                id, user_id, source, source_item_id, metric_name,
                value_num, unit, occurred_at, window_start, window_end,
                ingested_at, attributes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                value_num = excluded.value_num,
                unit = excluded.unit,
                window_start = excluded.window_start,
                window_end = excluded.window_end,
                ingested_at = excluded.ingested_at,
                attributes_json = excluded.attributes_json
            """,
            (
                metric,
                user_id,
                source,
                source_item_id or metric,
                metric_name,
                float(value),
                unit,
                occurred_at,
                window_start,
                window_end,
                _now(),
                json.dumps(attributes or {}, ensure_ascii=False),
            ),
        )
    return metric


def list_metrics(
    db_path: str | Path,
    *,
    user_id: str = DEFAULT_USER_ID,
    metric_name: str | None = None,
    since: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if not resolve_db_path(db_path).is_file():
        return []
    clauses = ["user_id = ?"]
    params: list[Any] = [user_id]
    if metric_name:
        clauses.append("metric_name = ?")
        params.append(metric_name)
    if since:
        clauses.append("occurred_at >= ?")
        params.append(since)
    params.append(max(1, int(limit)))
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM health_metrics
            WHERE {' AND '.join(clauses)}
            ORDER BY occurred_at DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
    return [dict(row) for row in rows]


def latest_metric(
    db_path: str | Path,
    metric_name: str,
    *,
    user_id: str = DEFAULT_USER_ID,
) -> dict[str, Any] | None:
    rows = list_metrics(
        db_path, user_id=user_id, metric_name=metric_name, limit=1
    )
    return rows[0] if rows else None


def upsert_event(
    db_path: str | Path,
    *,
    event_id: str,
    user_id: str = DEFAULT_USER_ID,
    source: str = DEFAULT_SOURCE,
    kind: str = "alert",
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
            ) VALUES (?, ?, 'health', ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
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
                kind,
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
    db_path: str | Path,
    *,
    user_id: str = DEFAULT_USER_ID,
    kind: str = "alert",
) -> list[dict[str, Any]]:
    if not resolve_db_path(db_path).is_file():
        return []
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM derived_events
            WHERE user_id = ? AND kind = ? AND acked_at IS NULL
            ORDER BY occurred_at DESC
            """,
            (user_id, kind),
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        event = dict(row)
        try:
            event["metrics"] = json.loads(str(row["metrics_json"] or "{}"))
        except json.JSONDecodeError:
            event["metrics"] = {}
        events.append(event)
    return events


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
        # Older health.db created before the oauth_tokens migration.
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
            INSERT INTO sync_state (
                source, user_id, cursor, last_sync_at, status
            ) VALUES (?, ?, ?, ?, ?)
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


def ack_events(
    db_path: str | Path,
    event_ids: list[str],
    *,
    user_id: str = DEFAULT_USER_ID,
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
