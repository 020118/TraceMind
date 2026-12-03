"""Durable operation journal and outbound outbox.

The model may decide *what* to do, but this store records *where execution is*
before a destructive side effect happens.  SQLite uses WAL plus FULL
synchronous mode so a process restart can reconcile unfinished work.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
CONFIRMED = "CONFIRMED"
RUNNING = "RUNNING"
SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
NEEDS_REVIEW = "NEEDS_REVIEW"

TASK_RUNNING = "RUNNING"
TASK_SUCCEEDED = "SUCCEEDED"
TASK_FAILED = "FAILED"
TASK_CANCELLED = "CANCELLED"
TASK_INTERRUPTED = "INTERRUPTED"
TASK_NEEDS_REVIEW = "NEEDS_REVIEW"

# Turn step ledger.  PENDING means the step was planned but had not started when
# the process stopped, so it is safe to execute on resume.  RUNNING/UNKNOWN
# means the side effect may have happened and must be reviewed.
STEP_PENDING = "PENDING"
STEP_RUNNING = "RUNNING"
STEP_SUCCEEDED = "SUCCEEDED"
STEP_FAILED = "FAILED"
STEP_UNKNOWN = "UNKNOWN"
STEP_AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"

STEP_USER = "user"
STEP_CONTEXT = "context"
STEP_MODEL = "model_call"
STEP_TOOL = "tool_call"
STEP_FINAL = "final"
STEP_RESUME = "resume"

TERMINAL_STEP_STATUSES = frozenset(
    {STEP_SUCCEEDED, STEP_FAILED, STEP_UNKNOWN, STEP_AWAITING_CONFIRMATION}
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class OperationRecord:
    operation_id: str
    session_key: str
    channel: str
    chat_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: str
    result: str
    error: str
    created_at: str
    updated_at: str
    expires_at: str | None
    spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TaskRunRecord:
    """Durable trace for one passive Agent turn."""

    trace_id: str
    session_key: str
    channel: str
    chat_id: str
    user_content: str
    status: str
    phase: str
    iteration: int
    checkpoint: dict[str, Any]
    tool_chain: list[dict[str, Any]]
    error: str
    created_at: str
    updated_at: str
    completed_at: str | None


@dataclass(frozen=True, slots=True)
class TurnStepRecord:
    """One committed or in-flight step of an Agent turn."""

    trace_id: str
    seq: int
    kind: str
    status: str
    call_id: str
    tool_name: str
    arguments_hash: str
    idempotency_key: str
    operation_id: str
    payload: dict[str, Any]
    error: str
    started_at: str
    finished_at: str | None


class ReliabilityStore:
    """Small SQLite store shared by the Agent loop and outbound dispatcher."""

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = path
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tool_operations (
                    operation_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT '',
                    chat_id TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_tool_operations_session_status
                ON tool_operations(session_key, status, created_at);

                CREATE TABLE IF NOT EXISTS outbound_outbox (
                    outbox_id TEXT PRIMARY KEY,
                    channel TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    sent_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_outbound_outbox_status
                ON outbound_outbox(status, created_at);

                CREATE TABLE IF NOT EXISTS task_runs (
                    trace_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT '',
                    chat_id TEXT NOT NULL DEFAULT '',
                    user_content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL DEFAULT '',
                    iteration INTEGER NOT NULL DEFAULT 0,
                    checkpoint_json TEXT NOT NULL DEFAULT '{}',
                    tool_chain_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_task_runs_session_updated
                ON task_runs(session_key, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_task_runs_status
                ON task_runs(status, updated_at);

                CREATE TABLE IF NOT EXISTS turn_steps (
                    trace_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    call_id TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL DEFAULT '',
                    arguments_hash TEXT NOT NULL DEFAULT '',
                    idempotency_key TEXT NOT NULL DEFAULT '',
                    operation_id TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    PRIMARY KEY (trace_id, seq)
                );

                CREATE INDEX IF NOT EXISTS idx_turn_steps_trace
                ON turn_steps(trace_id, seq);

                CREATE TABLE IF NOT EXISTS model_usage (
                    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL DEFAULT '',
                    session_key TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL,
                    purpose TEXT NOT NULL DEFAULT 'agent',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_model_usage_created
                ON model_usage(created_at);
                CREATE INDEX IF NOT EXISTS idx_model_usage_model
                ON model_usage(model, created_at);
                """
            )
            self._ensure_operation_columns()
            self._conn.commit()

    def record_model_usage(
        self,
        *,
        trace_id: str,
        session_key: str,
        model: str,
        purpose: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Persist one model call for usage and cost reporting."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO model_usage (
                    trace_id, session_key, model, purpose,
                    prompt_tokens, completion_tokens, total_tokens,
                    estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trace_id or ""),
                    str(session_key or ""),
                    str(model or ""),
                    str(purpose or "agent"),
                    max(0, int(prompt_tokens or 0)),
                    max(0, int(completion_tokens or 0)),
                    max(0, int(total_tokens or 0)),
                    max(0.0, float(estimated_cost_usd or 0.0)),
                    _now(),
                ),
            )
            self._conn.commit()

    def model_usage_summary(self) -> dict[str, Any]:
        """Return aggregate model calls, token counts and estimated cost."""
        with self._lock:
            totals = self._conn.execute(
                """
                SELECT COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens,
                       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost_usd
                FROM model_usage
                """
            ).fetchone()
            rows = self._conn.execute(
                """
                SELECT model,
                       COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens,
                       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost_usd
                FROM model_usage
                GROUP BY model
                ORDER BY total_tokens DESC, model ASC
                """
            ).fetchall()
            purpose_rows = self._conn.execute(
                """
                SELECT purpose,
                       COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens,
                       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost_usd
                FROM model_usage
                GROUP BY purpose
                ORDER BY total_tokens DESC, purpose ASC
                """
            ).fetchall()

        def _row(
            row: Any,
            *,
            group_field: str | None = "model",
        ) -> dict[str, Any]:
            return {
                **(
                    {group_field: str(row[group_field])}
                    if group_field is not None
                    else {}
                ),
                "calls": int(row["calls"] or 0),
                "prompt_tokens": int(row["prompt_tokens"] or 0),
                "completion_tokens": int(row["completion_tokens"] or 0),
                "total_tokens": int(row["total_tokens"] or 0),
                "estimated_cost_usd": round(float(row["estimated_cost_usd"] or 0), 8),
            }

        return {
            **(_row(totals, group_field=None) if totals is not None else {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            }),
            "by_model": [_row(row) for row in rows],
            "by_purpose": [
                _row(row, group_field="purpose") for row in purpose_rows
            ],
        }

    def today_cost_usd(self) -> float:
        """Return total estimated LLM cost (USD) recorded since UTC midnight."""
        day_prefix = datetime.now(UTC).strftime("%Y-%m-%d")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total
                FROM model_usage
                WHERE created_at >= ?
                """,
                (day_prefix,),
            ).fetchone()
        return round(float(row["total"] or 0.0), 8) if row is not None else 0.0

    def _ensure_operation_columns(self) -> None:
        rows = self._conn.execute("PRAGMA table_info(tool_operations)").fetchall()
        existing = {str(row["name"]) for row in rows}
        if "channel" not in existing:
            self._conn.execute(
                "ALTER TABLE tool_operations ADD COLUMN channel TEXT NOT NULL DEFAULT ''"
            )
        if "chat_id" not in existing:
            self._conn.execute(
                "ALTER TABLE tool_operations ADD COLUMN chat_id TEXT NOT NULL DEFAULT ''"
            )
        if "spec_json" not in existing:
            self._conn.execute(
                "ALTER TABLE tool_operations ADD COLUMN spec_json TEXT NOT NULL DEFAULT '{}'"
            )

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            try:
                self.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def create_pending_operation(
        self,
        *,
        session_key: str,
        channel: str = "",
        chat_id: str = "",
        tool_name: str,
        arguments: dict[str, Any],
        spec: dict[str, Any] | None = None,
        expires_in: timedelta = timedelta(minutes=30),
    ) -> OperationRecord:
        now = _now()
        expires_at = (datetime.now(UTC) + expires_in).isoformat()
        operation_id = uuid.uuid4().hex
        payload = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
        spec_payload = json.dumps(spec or {}, ensure_ascii=False, sort_keys=True)
        with self._lock:
            # A session may have only one live confirmation.  Replacing it is
            # explicit and durable rather than silently overwriting a dict.
            self._conn.execute(
                """
                UPDATE tool_operations
                SET status = ?, error = ?, updated_at = ?
                WHERE session_key = ? AND status = ?
                """,
                (
                    CANCELLED,
                    "被同一会话中的新确认请求替换",
                    now,
                    session_key,
                    PENDING_CONFIRMATION,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO tool_operations (
                    operation_id, session_key, channel, chat_id,
                    tool_name, arguments_json, spec_json,
                    status, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    operation_id,
                    session_key,
                    channel,
                    chat_id,
                    tool_name,
                    payload,
                    spec_payload,
                    PENDING_CONFIRMATION,
                    now,
                    now,
                    expires_at,
                ),
            )
            self._conn.commit()
        record = self.get_operation(operation_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("创建工具操作日志失败")
        return record

    def create_task_run(
        self,
        *,
        session_key: str,
        channel: str,
        chat_id: str,
        user_content: str,
    ) -> TaskRunRecord:
        """Create a durable trace before the first model call."""
        now = _now()
        trace_id = f"trace_{uuid.uuid4().hex}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO task_runs (
                    trace_id, session_key, channel, chat_id, user_content,
                    status, phase, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_key,
                    channel,
                    chat_id,
                    user_content,
                    TASK_RUNNING,
                    "starting",
                    now,
                    now,
                ),
            )
            self._conn.commit()
        record = self.get_task_run(trace_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("创建任务追踪记录失败")
        return record

    def update_task_run(
        self,
        trace_id: str,
        *,
        status: str | None = None,
        phase: str | None = None,
        iteration: int | None = None,
        checkpoint: dict[str, Any] | None = None,
        tool_chain: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> TaskRunRecord:
        now = _now()
        assignments = ["updated_at = ?"]
        params: list[Any] = [now]
        if status is not None:
            assignments.append("status = ?")
            params.append(status)
        if phase is not None:
            assignments.append("phase = ?")
            params.append(phase)
        if iteration is not None:
            assignments.append("iteration = ?")
            params.append(max(0, int(iteration)))
        if checkpoint is not None:
            assignments.append("checkpoint_json = ?")
            params.append(json.dumps(checkpoint, ensure_ascii=False, default=str))
        if tool_chain is not None:
            assignments.append("tool_chain_json = ?")
            params.append(json.dumps(tool_chain, ensure_ascii=False, default=str))
        if error is not None:
            assignments.append("error = ?")
            params.append(str(error)[:4000])
        if status in {TASK_SUCCEEDED, TASK_FAILED, TASK_CANCELLED, TASK_INTERRUPTED, TASK_NEEDS_REVIEW}:
            assignments.append("completed_at = COALESCE(completed_at, ?)")
            params.append(now)
        params.append(trace_id)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE task_runs SET {', '.join(assignments)} WHERE trace_id = ?",
                tuple(params),
            )
            self._conn.commit()
        if cursor.rowcount == 0:
            raise KeyError(f"未知任务追踪: {trace_id}")
        record = self.get_task_run(trace_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("任务追踪状态更新失败")
        return record

    def get_task_run(self, trace_id: str) -> TaskRunRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM task_runs WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        return self._task_from_row(row) if row is not None else None

    def list_task_runs(
        self,
        *,
        session_key: str | None = None,
        limit: int = 100,
    ) -> list[TaskRunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_key:
            clauses.append("session_key = ?")
            params.append(session_key)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM task_runs {where} ORDER BY updated_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def list_recoverable_tasks(self) -> list[TaskRunRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM task_runs
                WHERE status = ?
                ORDER BY created_at ASC
                """,
                (TASK_RUNNING,),
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def append_turn_step(
        self,
        trace_id: str,
        *,
        kind: str,
        status: str = STEP_PENDING,
        call_id: str = "",
        tool_name: str = "",
        arguments_hash: str = "",
        idempotency_key: str = "",
        operation_id: str = "",
        payload: dict[str, Any] | None = None,
        error: str = "",
    ) -> TurnStepRecord:
        """Append one ordered step to a turn's durable execution ledger."""
        now = _now()
        payload_json = json.dumps(payload or {}, ensure_ascii=False, default=str)
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM turn_steps WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            seq = int(row["next_seq"] if row is not None else 1)
            self._conn.execute(
                """
                INSERT INTO turn_steps (
                    trace_id, seq, kind, status, call_id, tool_name,
                    arguments_hash, idempotency_key, operation_id, payload_json, error,
                    started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    seq,
                    kind,
                    status,
                    call_id,
                    tool_name,
                    arguments_hash,
                    idempotency_key,
                    operation_id,
                    payload_json,
                    error[:4000],
                    now,
                    None if status in {STEP_PENDING, STEP_RUNNING} else now,
                ),
            )
            self._conn.commit()
            step_row = self._conn.execute(
                "SELECT * FROM turn_steps WHERE trace_id = ? AND seq = ?",
                (trace_id, seq),
            ).fetchone()
        if step_row is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("写入 turn step 失败")
        return self._step_from_row(step_row)

    def update_turn_step(
        self,
        trace_id: str,
        seq: int,
        *,
        status: str,
        payload: dict[str, Any] | None = None,
        error: str | None = None,
        operation_id: str = "",
    ) -> TurnStepRecord:
        """Update an existing step; terminal statuses close ``finished_at``."""
        now = _now()
        assignments = ["status = ?"]
        params: list[Any] = [status]
        if payload is not None:
            assignments.append("payload_json = ?")
            params.append(json.dumps(payload, ensure_ascii=False, default=str))
        if error is not None:
            assignments.append("error = ?")
            params.append(str(error)[:4000])
        if operation_id:
            assignments.append("operation_id = ?")
            params.append(operation_id)
        if status in TERMINAL_STEP_STATUSES:
            assignments.append("finished_at = COALESCE(finished_at, ?)")
            params.append(now)
        params.extend([trace_id, int(seq)])
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE turn_steps SET {', '.join(assignments)} "
                "WHERE trace_id = ? AND seq = ?",
                tuple(params),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"未知 turn step: {trace_id}#{seq}")
            row = self._conn.execute(
                "SELECT * FROM turn_steps WHERE trace_id = ? AND seq = ?",
                (trace_id, int(seq)),
            ).fetchone()
        if row is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("读取 turn step 失败")
        return self._step_from_row(row)

    def list_turn_steps(self, trace_id: str) -> list[TurnStepRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turn_steps WHERE trace_id = ? ORDER BY seq ASC",
                (trace_id,),
            ).fetchall()
        return [self._step_from_row(row) for row in rows]

    def finalize_interrupted_steps(self, trace_id: str, *, error: str = "") -> int:
        """Mark in-flight steps as UNKNOWN; PENDING steps stay resumable."""
        now = _now()
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE turn_steps
                SET status = ?, error = CASE WHEN error = '' THEN ? ELSE error END,
                    finished_at = COALESCE(finished_at, ?)
                WHERE trace_id = ? AND status = ?
                """,
                (STEP_UNKNOWN, error[:4000], now, trace_id, STEP_RUNNING),
            )
            self._conn.commit()
            return int(cursor.rowcount or 0)

    def reset_task_for_resume(self, trace_id: str) -> TaskRunRecord:
        """Reopen a terminal task for a continue operation."""
        now = _now()
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE task_runs
                SET status = ?, phase = ?, error = '', completed_at = NULL,
                    updated_at = ?
                WHERE trace_id = ?
                """,
                (TASK_RUNNING, "resuming", now, trace_id),
            )
            self._conn.commit()
        if cursor.rowcount == 0:
            raise KeyError(f"未知任务追踪: {trace_id}")
        record = self.get_task_run(trace_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("任务追踪状态更新失败")
        return record

    def finish_operation(
        self,
        operation_id: str,
        *,
        status: str,
        result: str,
        error: str = "",
        outbound_payload: dict[str, Any] | None = None,
    ) -> tuple[OperationRecord, str]:
        """Atomically finish an operation and reserve its durable reply."""

        now = _now()
        outbox_id = uuid.uuid4().hex if outbound_payload is not None else ""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                current = self._conn.execute(
                    "SELECT status FROM tool_operations WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if current is None:
                    raise KeyError(f"未知操作: {operation_id}")
                if str(current["status"]) != RUNNING:
                    raise ValueError(
                        f"操作 {operation_id} 当前状态 {current['status']}，不能结束"
                    )
                self._conn.execute(
                    """
                    UPDATE tool_operations
                    SET status = ?, result = ?, error = ?, updated_at = ?
                    WHERE operation_id = ?
                    """,
                    (status, result, error, now, operation_id),
                )
                if outbound_payload is not None:
                    self._conn.execute(
                        """
                        INSERT INTO outbound_outbox (
                            outbox_id, channel, chat_id, payload_json,
                            status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?)
                        """,
                        (
                            outbox_id,
                            str(outbound_payload.get("channel", "")),
                            str(outbound_payload.get("chat_id", "")),
                            json.dumps(
                                outbound_payload,
                                ensure_ascii=False,
                                default=str,
                            ),
                            now,
                            now,
                        ),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        record = self.get_operation(operation_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("工具操作完成状态写入失败")
        return record, outbox_id

    def get_operation(self, operation_id: str) -> OperationRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tool_operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return self._operation_from_row(row) if row is not None else None

    def get_pending_operation(self, session_key: str) -> OperationRecord | None:
        now = _now()
        with self._lock:
            expired = self._conn.execute(
                """
                SELECT operation_id FROM tool_operations
                WHERE session_key = ? AND status = ?
                  AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (session_key, PENDING_CONFIRMATION, now),
            ).fetchall()
            if expired:
                self._conn.execute(
                    """
                    UPDATE tool_operations
                    SET status = ?, error = ?, updated_at = ?
                    WHERE session_key = ? AND status = ?
                      AND expires_at IS NOT NULL AND expires_at <= ?
                    """,
                    (
                        CANCELLED,
                        "确认请求已过期",
                        now,
                        session_key,
                        PENDING_CONFIRMATION,
                        now,
                    ),
                )
                self._conn.commit()
            row = self._conn.execute(
                """
                SELECT * FROM tool_operations
                WHERE session_key = ? AND status = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (session_key, PENDING_CONFIRMATION),
            ).fetchone()
        return self._operation_from_row(row) if row is not None else None

    def transition_operation(
        self,
        operation_id: str,
        *,
        to_status: str,
        allowed_from: Iterable[str] | None = None,
        result: str | None = None,
        error: str | None = None,
    ) -> OperationRecord:
        now = _now()
        with self._lock:
            current = self._conn.execute(
                "SELECT status FROM tool_operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
            if current is None:
                raise KeyError(f"未知操作: {operation_id}")
            allowed = set(allowed_from or ())
            if allowed and str(current["status"]) not in allowed:
                raise ValueError(
                    f"操作 {operation_id} 当前状态 {current['status']}，"
                    f"不能转换为 {to_status}"
                )
            assignments = ["status = ?", "updated_at = ?"]
            params: list[Any] = [to_status, now]
            if result is not None:
                assignments.append("result = ?")
                params.append(result)
            if error is not None:
                assignments.append("error = ?")
                params.append(error)
            params.append(operation_id)
            self._conn.execute(
                f"UPDATE tool_operations SET {', '.join(assignments)} "
                "WHERE operation_id = ?",
                tuple(params),
            )
            self._conn.commit()
        record = self.get_operation(operation_id)
        if record is None:  # pragma: no cover - SQLite invariant
            raise RuntimeError("工具操作状态更新失败")
        return record

    def list_recoverable_operations(self) -> list[OperationRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM tool_operations
                WHERE status IN (?, ?)
                ORDER BY created_at ASC
                """,
                (CONFIRMED, RUNNING),
            ).fetchall()
        return [self._operation_from_row(row) for row in rows]

    def enqueue_outbound(self, payload: dict[str, Any]) -> str:
        outbox_id = uuid.uuid4().hex
        now = _now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO outbound_outbox (
                    outbox_id, channel, chat_id, payload_json,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    outbox_id,
                    str(payload.get("channel", "")),
                    str(payload.get("chat_id", "")),
                    json.dumps(payload, ensure_ascii=False, default=str),
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return outbox_id

    def list_pending_outbound(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT outbox_id, payload_json, attempts
                FROM outbound_outbox
                WHERE status = 'PENDING'
                ORDER BY created_at ASC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["payload_json"]))
            payload["outbox_id"] = str(row["outbox_id"])
            payload["attempts"] = int(row["attempts"] or 0)
            results.append(payload)
        return results

    def get_outbound_status(self, outbox_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM outbound_outbox WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
        return str(row["status"]) if row is not None else None

    def stats(self) -> dict[str, int]:
        with self._lock:
            operation_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS count FROM tool_operations GROUP BY status"
            ).fetchall()
            outbox_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS count FROM outbound_outbox GROUP BY status"
            ).fetchall()
            task_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS count FROM task_runs GROUP BY status"
            ).fetchall()
        result = {
            f"operations_{str(row['status']).lower()}": int(row["count"])
            for row in operation_rows
        }
        result.update(
            {
                f"outbox_{str(row['status']).lower()}": int(row["count"])
                for row in outbox_rows
            }
        )
        result.update(
            {
                f"tasks_{str(row['status']).lower()}": int(row["count"])
                for row in task_rows
            }
        )
        return result

    def record_outbound_failure(self, outbox_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE outbound_outbox
                SET attempts = attempts + 1, last_error = ?, updated_at = ?
                WHERE outbox_id = ? AND status = 'PENDING'
                """,
                (error, _now(), outbox_id),
            )
            self._conn.commit()

    def mark_outbound_sent(self, outbox_id: str) -> None:
        now = _now()
        with self._lock:
            self._conn.execute(
                """
                UPDATE outbound_outbox
                SET status = 'SENT', updated_at = ?, sent_at = ?
                WHERE outbox_id = ?
                """,
                (now, now, outbox_id),
            )
            self._conn.commit()

    def mark_outbound_dead(self, outbox_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE outbound_outbox
                SET status = 'DEAD', last_error = ?, updated_at = ?
                WHERE outbox_id = ? AND status = 'PENDING'
                """,
                (error, _now(), outbox_id),
            )
            self._conn.commit()

    @staticmethod
    def _operation_from_row(row: sqlite3.Row) -> OperationRecord:
        raw_spec = row["spec_json"] if "spec_json" in row.keys() else "{}"
        try:
            spec = json.loads(str(raw_spec or "{}"))
        except json.JSONDecodeError:
            spec = {}
        return OperationRecord(
            operation_id=str(row["operation_id"]),
            session_key=str(row["session_key"]),
            channel=str(row["channel"] or ""),
            chat_id=str(row["chat_id"] or ""),
            tool_name=str(row["tool_name"]),
            arguments=json.loads(str(row["arguments_json"])),
            status=str(row["status"]),
            result=str(row["result"] or ""),
            error=str(row["error"] or ""),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            expires_at=str(row["expires_at"]) if row["expires_at"] else None,
            spec=spec if isinstance(spec, dict) else {},
        )

    @staticmethod
    def _step_from_row(row: sqlite3.Row) -> TurnStepRecord:
        try:
            payload = json.loads(str(row["payload_json"] or "{}"))
        except json.JSONDecodeError:
            payload = {}
        return TurnStepRecord(
            trace_id=str(row["trace_id"]),
            seq=int(row["seq"]),
            kind=str(row["kind"]),
            status=str(row["status"]),
            call_id=str(row["call_id"] or ""),
            tool_name=str(row["tool_name"] or ""),
            arguments_hash=str(row["arguments_hash"] or ""),
            idempotency_key=str(row["idempotency_key"] or ""),
            operation_id=str(row["operation_id"] or ""),
            payload=payload if isinstance(payload, dict) else {},
            error=str(row["error"] or ""),
            started_at=str(row["started_at"]),
            finished_at=str(row["finished_at"]) if row["finished_at"] else None,
        )

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> TaskRunRecord:
        try:
            checkpoint = json.loads(str(row["checkpoint_json"] or "{}"))
        except json.JSONDecodeError:
            checkpoint = {}
        try:
            tool_chain = json.loads(str(row["tool_chain_json"] or "[]"))
        except json.JSONDecodeError:
            tool_chain = []
        return TaskRunRecord(
            trace_id=str(row["trace_id"]),
            session_key=str(row["session_key"]),
            channel=str(row["channel"] or ""),
            chat_id=str(row["chat_id"] or ""),
            user_content=str(row["user_content"] or ""),
            status=str(row["status"]),
            phase=str(row["phase"] or ""),
            iteration=int(row["iteration"] or 0),
            checkpoint=checkpoint if isinstance(checkpoint, dict) else {},
            tool_chain=tool_chain if isinstance(tool_chain, list) else [],
            error=str(row["error"] or ""),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=(
                str(row["completed_at"]) if row["completed_at"] else None
            ),
        )


__all__ = [
    "CANCELLED",
    "CONFIRMED",
    "FAILED",
    "NEEDS_REVIEW",
    "OperationRecord",
    "PENDING_CONFIRMATION",
    "RUNNING",
    "ReliabilityStore",
    "SUCCEEDED",
    "TASK_CANCELLED",
    "TASK_FAILED",
    "TASK_INTERRUPTED",
    "TASK_NEEDS_REVIEW",
    "TASK_RUNNING",
    "TASK_SUCCEEDED",
    "TaskRunRecord",
    "TurnStepRecord",
    "STEP_AWAITING_CONFIRMATION",
    "STEP_CONTEXT",
    "STEP_FAILED",
    "STEP_FINAL",
    "STEP_MODEL",
    "STEP_PENDING",
    "STEP_RESUME",
    "STEP_RUNNING",
    "STEP_SUCCEEDED",
    "STEP_TOOL",
    "STEP_UNKNOWN",
    "STEP_USER",
]
