"""SQLite-backed reusable prompt template & workflow store."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BUILTIN_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "builtin_research",
        "title": "多 Agent 深度并行调研",
        "slash_command": "/research",
        "category": "调研",
        "mode": "deep",
        "prompt": "请使用并行调研思路，从技术原理、主流方案对比、潜在风险与落地建议四个维度，深入分析以下主题：\n",
    },
    {
        "id": "builtin_review",
        "title": "代码安全与架构审查",
        "slash_command": "/review",
        "category": "开发",
        "mode": "deep",
        "prompt": "请检查当前仓库的变更或我提供的代码，重点排查安全漏洞、边界条件、并发竞争与可维护性问题，并给出具体修复建议：\n",
    },
    {
        "id": "builtin_sandbox",
        "title": "沙箱数据分析与计算",
        "slash_command": "/sandbox",
        "category": "分析",
        "mode": "balanced",
        "prompt": "请编写纯 Python 代码并在沙箱中运行，帮我完成以下数据分析、统计验证或算法推导：\n",
    },
    {
        "id": "builtin_summarize",
        "title": "长文与会议纪要提炼",
        "slash_command": "/summarize",
        "category": "效率",
        "mode": "fast",
        "prompt": "请将以下内容提炼为结构化摘要（包含核心结论、关键数据与待办行动项）：\n",
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PromptTemplateStore:
    """Thread-safe SQLite store for user and built-in prompt workflows."""

    def __init__(self, db_path: Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_templates (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    slash_command TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '自定义',
                    prompt TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'balanced',
                    is_builtin INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def _seed_defaults(self) -> None:
        now = _utc_now()
        with self._lock:
            count = self._conn.execute(
                "SELECT COUNT(*) AS c FROM prompt_templates"
            ).fetchone()["c"]
            if int(count) > 0:
                return
            for item in _BUILTIN_TEMPLATES:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO prompt_templates (
                        id, title, slash_command, category, prompt, mode,
                        is_builtin, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        item["id"],
                        item["title"],
                        item["slash_command"],
                        item["category"],
                        item["prompt"],
                        item["mode"],
                        now,
                        now,
                    ),
                )
            self._conn.commit()

    def list_templates(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, slash_command, category, prompt, mode,
                       is_builtin, created_at, updated_at
                FROM prompt_templates
                ORDER BY is_builtin ASC, updated_at DESC
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def create_template(
        self,
        *,
        title: str,
        prompt: str,
        slash_command: str = "",
        category: str = "自定义",
        mode: str = "balanced",
    ) -> dict[str, Any]:
        clean_title = " ".join(title.split())[:60]
        clean_prompt = prompt.strip()[:4000]
        if not clean_title or not clean_prompt:
            raise ValueError("模板名称与提示词内容不能为空")
        clean_slash = slash_command.strip()
        if clean_slash and not clean_slash.startswith("/"):
            clean_slash = f"/{clean_slash}"
        clean_slash = clean_slash[:24]
        clean_mode = mode if mode in {"fast", "balanced", "deep"} else "balanced"
        clean_cat = (category.strip() or "自定义")[:20]

        tid = f"tpl_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO prompt_templates (
                    id, title, slash_command, category, prompt, mode,
                    is_builtin, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (tid, clean_title, clean_slash, clean_cat, clean_prompt, clean_mode, now, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM prompt_templates WHERE id = ?", (tid,)
            ).fetchone()
        return self._row_to_dict(row)

    def delete_template(self, template_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM prompt_templates WHERE id = ?", (template_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "slash_command": str(row["slash_command"] or ""),
            "category": str(row["category"] or "自定义"),
            "prompt": str(row["prompt"]),
            "mode": str(row["mode"] or "balanced"),
            "is_builtin": bool(row["is_builtin"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
