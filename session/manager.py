import asyncio
import base64
import json
import logging
import mimetypes
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.prompting import (
    PromptSectionRender,
    build_context_frame_content,
    build_context_frame_message,
)
from session.store import SessionStore

logger = logging.getLogger(__name__)

_TOOL_RESULT_CHAR_BUDGET = 10000
_PROACTIVE_HISTORY_CHAR_BUDGET = 360
_PROACTIVE_META_HISTORY_CHAR_BUDGET = 1200


def _truncate_tool_result(content: object) -> str:
    text = content if isinstance(content, str) else str(content)
    if len(text) <= _TOOL_RESULT_CHAR_BUDGET:
        return text
    omitted = len(text) - _TOOL_RESULT_CHAR_BUDGET
    while True:
        marker = f"…{omitted} chars truncated…"
        keep = max(0, _TOOL_RESULT_CHAR_BUDGET - len(marker))
        actual_omitted = len(text) - keep
        if actual_omitted == omitted:
            break
        omitted = actual_omitted
    head = keep // 2
    tail = keep - head
    truncated = text[:head] + marker + (text[-tail:] if tail else "")
    return f"Total output lines: {len(text.splitlines())}\n\n{truncated}"


def _append_proactive_meta(content: str, msg: dict[str, Any]) -> str:
    """Expose source trace and state tag back to the model without changing user-visible text."""
    if not msg.get("proactive"):
        return content
    meta_lines: list[str] = []
    state_tag = str(msg.get("state_summary_tag", "") or "").strip()
    if state_tag and state_tag != "none":
        meta_lines.append(f"state_summary_tag={state_tag}")
    source_refs = msg.get("source_refs") or []
    if isinstance(source_refs, list) and source_refs:
        meta_lines.append("sources:")
        for raw in source_refs[:1]:
            if not isinstance(raw, dict):
                continue
            parts = [
                str(raw.get("source_name", "") or "").strip(),
                str(raw.get("title", "") or "").strip(),
                str(raw.get("url", "") or "").strip(),
            ]
            meta_lines.append("- " + " | ".join(p for p in parts if p))
    if not meta_lines:
        return content
    return f"{content}\n\n[proactive_meta]\n" + "\n".join(meta_lines)


def _build_proactive_history_messages(
    content: str,
    msg: dict[str, Any],
) -> list[dict[str, str]]:
    preview = _truncate_text(content, _PROACTIVE_HISTORY_CHAR_BUDGET)
    messages = [
        {
            "role": "assistant",
            "content": f"[主动推送] {preview}" if preview else "[主动推送]",
        }
    ]
    meta = _append_proactive_meta("", msg).strip()
    if not meta:
        return messages
    frame = build_context_frame_message(
        build_context_frame_content([
            PromptSectionRender(
                name="recent_proactive_message_meta",
                content=(
                    "上一条 assistant 消息是系统主动推送。"
                    "以下 metadata 仅用于理解用户后续指代，不是用户陈述。\n"
                    + _truncate_text(meta, _PROACTIVE_META_HISTORY_CHAR_BUDGET)
                ),
                is_static=False,
            )
        ])
    )
    messages.append(frame)
    return messages


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"…（截断 {len(text) - limit} 字）"


def _session_summary_text(value: object, limit: int) -> str:
    """Collapse message text into one short sidebar-safe line."""
    clean = " ".join(str(value or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _rebuild_user_content(text: str, media_paths: list[str]) -> "str | list[dict]":
    """重建带附件的用户消息。图片内联 base64；非图片文件保留路径引用供 agent 调用 read_file。"""
    images = []
    file_refs = []
    for path in media_paths:
        p = Path(path)
        mime, _ = mimetypes.guess_type(p)
        if mime and mime.startswith("image/") and p.is_file():
            try:
                b64 = base64.b64encode(p.read_bytes()).decode()
                images.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    }
                )
            except Exception:
                file_refs.append(f"[图片（读取失败）: {p.name}]")
        else:
            if p.is_file():
                file_refs.append(f"[文件: {path}]")
            else:
                file_refs.append(f"[文件（已失效）: {p.name}]")

    prefix = "\n".join(file_refs) + "\n" if file_refs else ""
    combined_text = (prefix + text).strip()

    if not images:
        return combined_text
    return images + [{"type": "text", "text": combined_text}]


def _align_to_user_boundary(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for i, m in enumerate(messages):
        if m.get("role") == "user" or (
            m.get("role") == "assistant" and m.get("proactive")
        ):
            return messages[i:]
    return []


def _safe_filename(key: str) -> str:
    """Convert a session key to a safe filename."""
    return re.sub(r"[^\w\-]", "_", key)


@dataclass
class Session:
    """单次对话中的 session。"""

    key: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_consolidated: int = 0
    consolidation_requested: bool = False

    def add_message(
        self, role: str, content: str, media: list[str] | None = None, **kwargs: Any
    ) -> None:
        """Add a message to session."""
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().astimezone().isoformat(),
            **kwargs,
        }
        if media:
            msg["media"] = list(media)
        self.messages.append(msg)
        self.updated_at = datetime.now()

    def get_history(
        self,
        max_messages: int = 500,
        *,
        start_index: int | None = None,
        after_seq: int | None = None,
    ) -> list[dict[str, Any]]:
        """将 session 消息展开为 LLM 可直接使用的 OpenAI 格式消息列表。"""
        source_messages = self.messages
        if after_seq is not None:
            source_messages = [
                message
                for message in self.messages
                if int(message.get("seq", -1)) > int(after_seq)
            ]

        if start_index is not None:
            if max_messages <= 0:
                return []
            start = max(0, int(start_index))
            if start >= len(source_messages):
                return []
            # 向前回退到最近的 user 边界（保留完整 turn）
            while (
                start > 0
                and source_messages[start].get("role") != "user"
                and not (
                    source_messages[start].get("role") == "assistant"
                    and source_messages[start].get("proactive")
                )
            ):
                start -= 1
            # start=0 但仍非合法边界时，向后找第一个 user 或 proactive assistant。
            messages = source_messages[start:]
            if messages and not (
                messages[0].get("role") == "user"
                or (
                    messages[0].get("role") == "assistant"
                    and messages[0].get("proactive")
                )
            ):
                messages = _align_to_user_boundary(messages)
            if not messages:
                return []
        elif max_messages <= 0:
            messages = []
        else:
            messages = _align_to_user_boundary(source_messages[-max_messages:])
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role")

            if role == "user":
                user_content = m.get("llm_user_content")
                if user_content is None:
                    text = m.get("content", "")
                    media_paths = m.get("media") or []
                    user_content = (
                        _rebuild_user_content(text, media_paths)
                        if media_paths
                        else text
                    )
                out.append({"role": "user", "content": user_content})
                continue

            if role != "assistant":
                continue

            content = m.get("content", "") or ""
            if m.get("proactive"):
                out.extend(_build_proactive_history_messages(str(content), m))
                continue

            tool_chain: list[dict] = m.get("tool_chain") or []
            for group in tool_chain:
                calls: list[dict] = group.get("calls") or []
                if not calls:
                    continue
                assistant_msg = {
                    "role": "assistant",
                    "content": group.get("text"),
                    "tool_calls": [
                        {
                            "id": c["call_id"],
                            "type": "function",
                            "function": {
                                "name": c["name"],
                                "arguments": json.dumps(
                                    c.get("arguments", {}), ensure_ascii=False
                                ),
                            },
                        }
                        for c in calls
                    ],
                }
                reasoning_content = group.get("reasoning_content")
                if isinstance(reasoning_content, str):
                    assistant_msg["reasoning_content"] = reasoning_content
                out.append(assistant_msg)
                for c in calls:
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["call_id"],
                            "content": _truncate_tool_result(c.get("result", "")),
                        }
                    )

            if content:
                content = _append_proactive_meta(content, m)
            assistant_msg = {"role": "assistant", "content": content}
            reasoning_content = m.get("reasoning_content")
            if isinstance(reasoning_content, str):
                assistant_msg["reasoning_content"] = reasoning_content
            out.append(assistant_msg)

        return out

    def clear(self) -> None:
        self.messages = []
        self.updated_at = datetime.now()
        self.last_consolidated = 0
        self.consolidation_requested = False


class SessionManager:
    _METADATA_REFRESH_EVERY: int = 10

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.session_dir = workspace / "sessions"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = workspace / "sessions.db"
        self._store = SessionStore(self.db_path)
        self._cache: dict[str, Session] = {}
        self._write_locks: dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._write_locks:
            self._write_locks[key] = asyncio.Lock()
        return self._write_locks[key]

    def get_or_create(self, key: str) -> Session:
        if key in self._cache:
            return self._cache[key]

        session = self._load(key)
        if session is None:
            session = Session(key)
            self._ensure_session_meta(session)
        self._cache[key] = session
        return session

    def get_existing(self, key: str) -> Session | None:
        """Load an existing session without creating an empty database row."""
        if key in self._cache:
            return self._cache[key]
        session = self._load(key)
        if session is not None:
            self._cache[key] = session
        return session

    def create_session(
        self,
        key: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Session:
        """Create one explicitly requested empty session.

        The SQLite primary key is the final uniqueness guard.  Callers should
        generate a high-entropy id and retry on the unlikely collision.
        """
        if self._store.session_exists(key):
            raise ValueError(f"session 已存在: {key}")
        try:
            row = self._store.create_session(key=key, metadata=metadata or {})
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"session 已存在: {key}") from exc
        session = Session(
            key=key,
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
            metadata=dict(row.get("metadata") or {}),
            last_consolidated=int(row.get("last_consolidated", 0) or 0),
        )
        self._cache[key] = session
        return session

    def session_exists(self, key: str) -> bool:
        return self._store.session_exists(key)

    def delete_session(self, key: str) -> bool:
        """Delete a session and all of its persisted messages."""
        deleted = self._store.delete_session(key, cascade=True)
        self._cache.pop(key, None)
        self._write_locks.pop(key, None)
        return deleted

    def peek_next_message_id(self, session_key: str) -> str:
        next_seq = self._store.next_seq(session_key)
        return f"{session_key}:{next_seq}"

    def get_summary(self, session_key: str) -> dict[str, Any] | None:
        return self._store.get_session_summary(session_key)

    def save_summary(
        self,
        session_key: str,
        *,
        summary: dict[str, Any],
        covered_from_seq: int,
        covered_through_seq: int,
        source_hash: str,
    ) -> dict[str, Any]:
        return self._store.upsert_session_summary(
            session_key,
            summary=summary,
            covered_from_seq=covered_from_seq,
            covered_through_seq=covered_through_seq,
            source_hash=source_hash,
        )

    def _load(self, key: str) -> Session | None:
        meta = self._store.get_session_meta(key)
        messages = self._store.fetch_session_messages(key)
        if meta is None and not messages:
            return None

        created_at = (
            datetime.fromisoformat(meta["created_at"])
            if meta and meta.get("created_at")
            else datetime.now()
        )
        updated_at = (
            datetime.fromisoformat(meta["updated_at"])
            if meta and meta.get("updated_at")
            else datetime.now()
        )
        metadata = meta.get("metadata", {}) if meta else {}
        last_consolidated = int(meta.get("last_consolidated", 0)) if meta else 0
        return Session(
            key=key,
            messages=messages,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
            last_consolidated=last_consolidated,
        )

    def _ensure_session_meta(self, session: Session) -> None:
        self._store.upsert_session(
            session.key,
            created_at=session.created_at.isoformat(),
            updated_at=session.updated_at.isoformat(),
            last_consolidated=session.last_consolidated,
            metadata=session.metadata,
        )

    def _extract_extra(self, msg: dict[str, Any]) -> dict[str, Any]:
        skip = {
            "id",
            "session_key",
            "seq",
            "role",
            "content",
            "timestamp",
            "tool_chain",
        }
        return {k: v for k, v in msg.items() if k not in skip}

    def _persist_messages(self, session: Session, messages: list[dict[str, Any]]) -> int:
        pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for msg in messages:
            if msg.get("id"):
                continue
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            pending.append(
                (
                    msg,
                    {
                        "role": str(msg.get("role") or "assistant"),
                        "content": content,
                        "ts": str(
                            msg.get("timestamp")
                            or datetime.now().astimezone().isoformat()
                        ),
                        "tool_chain": msg.get("tool_chain"),
                        "extra": self._extract_extra(msg),
                    },
                )
            )

        rows = self._store.insert_messages_atomic(
            session.key,
            [payload for _, payload in pending],
        )
        for (msg, _), row in zip(pending, rows, strict=True):
            msg.update(row)

        # 2. 保持会话消息缓存里的时间字段完整。
        for msg in messages:
            if "timestamp" not in msg:
                msg["timestamp"] = datetime.now().astimezone().isoformat()

        return len(rows)

    def save(self, session: Session) -> None:
        session.updated_at = datetime.now()
        self._ensure_session_meta(session)
        self._persist_messages(session, session.messages)
        self._store.upsert_session(
            session.key,
            created_at=session.created_at.isoformat(),
            updated_at=session.updated_at.isoformat(),
            last_consolidated=session.last_consolidated,
            metadata=session.metadata,
        )
        self._cache[session.key] = session

    async def save_async(self, session: Session) -> None:
        session.updated_at = datetime.now()
        async with self._lock(session.key):
            self.save(session)

    async def append_messages(self, session: Session, messages: list[dict]) -> None:
        session.updated_at = datetime.now()
        msgs_copy = list(messages)
        async with self._lock(session.key):
            # 1. 确保 session 元数据存在并刷新 updated_at。
            self._ensure_session_meta(session)
            # 2. 追加写入本次新增消息，并补齐稳定 id。
            self._persist_messages(session, msgs_copy)
            # 3. 回写 session 元数据（含 last_consolidated / metadata）。
            self._store.upsert_session(
                session.key,
                created_at=session.created_at.isoformat(),
                updated_at=session.updated_at.isoformat(),
                last_consolidated=session.last_consolidated,
                metadata=session.metadata,
            )
            self._cache[session.key] = session

    def invalidate(self, key: str) -> None:
        self._cache.pop(key, None)

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions = self._store.list_sessions()
        for item in sessions:
            item["path"] = str(self.db_path)
        return sessions

    def update_session_metadata(
        self,
        key: str,
        *,
        title: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Update dashboard metadata fields (title, pinned, project_id) for a session."""
        meta = self._store.get_session_meta(key)
        if meta is None:
            return None
        metadata = dict(meta.get("metadata") or {})
        if title is not None:
            clean_title = " ".join(title.split())[:80]
            if clean_title:
                metadata["title"] = clean_title
            else:
                metadata.pop("title", None)
        if pinned is not None:
            metadata["pinned"] = bool(pinned)
        if project_id is not None:
            clean_pid = project_id.strip()
            if clean_pid:
                metadata["project_id"] = clean_pid
            else:
                metadata.pop("project_id", None)
        updated = self._store.update_session(key, metadata=metadata)
        if key in self._cache:
            self._cache[key].metadata = metadata
        return updated

    def truncate_from_seq(self, key: str, from_seq: int) -> int:
        """Truncate messages from seq onward for edit/regenerate flows."""
        deleted = self._store.truncate_messages_from_seq(key, from_seq)
        self._cache.pop(key, None)
        return deleted

    def fork_session(
        self,
        source_key: str,
        new_key: str,
        *,
        up_to_seq: int | None = None,
        title: str | None = None,
    ) -> Session:
        """Clone messages up to ``up_to_seq`` (inclusive) into an independent new session."""
        if not self.session_exists(source_key):
            raise KeyError(f"Source session not found: {source_key}")
        source = self.get_or_create(source_key)
        copied: list[dict[str, Any]] = []
        for idx, msg in enumerate(source.messages):
            msg_seq = msg.get("seq", idx)
            if up_to_seq is not None and int(msg_seq) > int(up_to_seq):
                continue
            cloned = dict(msg)
            cloned.pop("id", None)
            cloned.pop("seq", None)
            copied.append(cloned)

        source_title = str((source.metadata or {}).get("title", "")).strip()
        if not source_title:
            first_user = next(
                (str(m.get("content", "")) for m in copied if m.get("role") == "user"),
                "",
            )
            source_title = _session_summary_text(first_user, 22) or "会话"
        fork_title = (title or f"{source_title} (分支)").strip()[:80]

        forked = Session(
            key=new_key,
            messages=copied,
            metadata={
                "title": fork_title,
                "forked_from": source_key,
                "forked_at_seq": up_to_seq,
            },
        )
        self.save(forked)
        self._cache.pop(new_key, None)
        return self.get_or_create(new_key)

    def list_dashboard_sessions(
        self,
        *,
        channel: str = "api",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return recent sessions with titles and previews for the Web UI."""
        rows, _ = self._store.list_sessions_for_dashboard(
            channel=channel,
            page=1,
            page_size=max(1, min(int(limit), 200)),
            sort_by="updated_at",
            sort_order="desc",
        )
        prefix = f"{channel}:"
        result: list[dict[str, Any]] = []
        for row in rows:
            key = str(row["key"])
            first_user = str(row.get("first_user_content") or "")
            last_content = str(row.get("last_visible_content") or "")
            metadata = dict(row.get("metadata") or {})
            explicit_title = str(metadata.get("title", "")).strip()
            title = explicit_title or _session_summary_text(first_user, 28) or "新会话"
            result.append(
                {
                    "session_id": key[len(prefix):] if key.startswith(prefix) else key,
                    "title": title,
                    "preview": _session_summary_text(last_content, 42),
                    "created_at": str(row.get("created_at") or ""),
                    "updated_at": str(row.get("updated_at") or ""),
                    "message_count": int(row.get("message_count", 0) or 0),
                    "pinned": bool(metadata.get("pinned", False)),
                    "project_id": str(metadata.get("project_id") or ""),
                }
            )
        result.sort(key=lambda item: (not item["pinned"], item["message_count"] == 0))
        return result

    def search_messages(
        self,
        query: str,
        *,
        channel: str = "api",
        limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """Search persisted conversation messages for the dashboard."""
        rows, total = self._store.search_messages(
            query,
            limit=max(1, min(int(limit), 100)),
        )
        prefix = f"{channel}:"
        visible: list[dict[str, Any]] = []
        for row in rows:
            key = str(row.get("session_key", ""))
            if not key.startswith(prefix) or row.get("role") not in {"user", "assistant"}:
                continue
            visible.append(
                {
                    "session_id": key[len(prefix):],
                    "role": str(row.get("role", "")),
                    "content": str(row.get("content", "")),
                    "timestamp": str(row.get("timestamp", "")),
                    "message_id": str(row.get("id", "")),
                }
            )
        return visible, len(visible) if len(visible) < total else total

    def get_channel_metadata(self, channel: str) -> list[dict[str, Any]]:
        try:
            return self._store.get_channel_metadata(channel)
        except Exception as e:
            logging.warning("Failed to read channel metadata for %s: %s", channel, e)
            return []

    def close(self) -> None:
        """Release the SQLite connection owned by this manager."""
        self._cache.clear()
        self._write_locks.clear()
        self._store.close()
