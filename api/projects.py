"""Project / Workspace registry and per-project shared memory store."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_DEFAULT_MEMORY_TEMPLATE = (
    "# 项目共享记忆\n\n"
    "<!-- 同一项目文件夹下的所有会话都会共享这里的上下文 -->\n"
)


@dataclass
class ProjectRecord:
    id: str
    name: str
    root_path: str
    description: str = ""
    collapsed: bool = False
    created_at: str = ""
    updated_at: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _registry_path(workspace: Path) -> Path:
    return Path(workspace).expanduser().resolve() / ".agent_state" / "projects.json"


def _fallback_memory_path(workspace: Path, project_id: str) -> Path:
    return (
        Path(workspace).expanduser().resolve()
        / ".agent_state"
        / "project_memories"
        / f"{project_id}.md"
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_records_unlocked(workspace: Path) -> list[ProjectRecord]:
    reg = _registry_path(workspace)
    if not reg.is_file():
        return []
    try:
        raw = json.loads(reg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("projects", []) if isinstance(raw, dict) else []
    records: list[ProjectRecord] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        records.append(
            ProjectRecord(
                id=str(item["id"]),
                name=str(item.get("name") or "未命名项目"),
                root_path=str(item.get("root_path") or ""),
                description=str(item.get("description") or ""),
                collapsed=bool(item.get("collapsed", False)),
                created_at=str(item.get("created_at") or ""),
                updated_at=str(item.get("updated_at") or ""),
            )
        )
    return records


def _save_records_unlocked(workspace: Path, records: list[ProjectRecord]) -> None:
    payload = {"version": 1, "projects": [asdict(r) for r in records]}
    _atomic_write_text(
        _registry_path(workspace),
        json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _resolve_project_dir(
    workspace: Path,
    raw_path: str,
    name: str,
    *,
    create_if_missing: bool,
) -> Path:
    ws_root = Path(workspace).expanduser().resolve()
    cleaned = raw_path.strip()
    if not cleaned:
        slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "-", name.strip()).strip("-")
        slug = slug[:48] or f"project-{uuid.uuid4().hex[:6]}"
        candidate = (ws_root / "projects" / slug).resolve()
    else:
        expanded = Path(cleaned).expanduser()
        if expanded.is_absolute():
            candidate = expanded.resolve()
        else:
            if ".." in expanded.parts:
                raise ValueError("相对路径不能包含 '..'")
            candidate = (ws_root / "projects" / expanded).resolve()
            if not candidate.is_relative_to(ws_root):
                raise ValueError("项目路径越界")

    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"目标路径不是文件夹：{candidate}")
    if not candidate.exists():
        if not create_if_missing:
            raise ValueError(f"目录不存在：{candidate}")
        candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def resolve_project_memory_path(workspace: Path, record: ProjectRecord) -> Path:
    """Return the shared MEMORY.md path for a project (preferring <root_path>/.tracemind/MEMORY.md)."""
    fallback = _fallback_memory_path(workspace, record.id)
    if record.root_path:
        primary = Path(record.root_path) / ".tracemind" / "MEMORY.md"
        if primary.is_file():
            return primary
        try:
            primary.parent.mkdir(parents=True, exist_ok=True)
            if os.access(primary.parent, os.W_OK):
                return primary
        except OSError:
            pass
    return fallback


def list_projects(workspace: Path) -> list[ProjectRecord]:
    with _LOCK:
        return _load_records_unlocked(workspace)


def get_project(workspace: Path, project_id: str) -> ProjectRecord | None:
    with _LOCK:
        for rec in _load_records_unlocked(workspace):
            if rec.id == project_id:
                return rec
        return None


def create_project(
    workspace: Path,
    *,
    name: str,
    root_path: str = "",
    description: str = "",
    create_if_missing: bool = True,
    initial_memory: str = "",
) -> ProjectRecord:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("项目名称不能为空")
    resolved_dir = _resolve_project_dir(
        workspace,
        root_path,
        clean_name,
        create_if_missing=create_if_missing,
    )
    now = _utc_now()
    record = ProjectRecord(
        id=f"proj-{uuid.uuid4().hex[:10]}",
        name=clean_name[:80],
        root_path=str(resolved_dir),
        description=description.strip()[:300],
        collapsed=False,
        created_at=now,
        updated_at=now,
    )
    with _LOCK:
        records = _load_records_unlocked(workspace)
        records.insert(0, record)
        _save_records_unlocked(workspace, records)

    mem_path = resolve_project_memory_path(workspace, record)
    if not mem_path.exists():
        content = initial_memory.strip() or _DEFAULT_MEMORY_TEMPLATE
        try:
            _atomic_write_text(mem_path, content)
        except OSError:
            _atomic_write_text(_fallback_memory_path(workspace, record.id), content)
    elif initial_memory.strip():
        write_project_memory(workspace, record.id, initial_memory.strip())
    return record


def update_project(
    workspace: Path,
    project_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    collapsed: bool | None = None,
) -> ProjectRecord | None:
    with _LOCK:
        records = _load_records_unlocked(workspace)
        target: ProjectRecord | None = None
        for rec in records:
            if rec.id == project_id:
                target = rec
                break
        if target is None:
            return None
        if name is not None:
            clean = name.strip()
            if not clean:
                raise ValueError("项目名称不能为空")
            target.name = clean[:80]
        if description is not None:
            target.description = description.strip()[:300]
        if collapsed is not None:
            target.collapsed = bool(collapsed)
        target.updated_at = _utc_now()
        _save_records_unlocked(workspace, records)
        return target


def delete_project(workspace: Path, project_id: str) -> bool:
    with _LOCK:
        records = _load_records_unlocked(workspace)
        remaining = [r for r in records if r.id != project_id]
        if len(remaining) == len(records):
            return False
        _save_records_unlocked(workspace, remaining)
        return True


def read_project_memory(workspace: Path, project_id: str) -> tuple[ProjectRecord, Path, str]:
    record = get_project(workspace, project_id)
    if record is None:
        raise KeyError(project_id)
    mem_path = resolve_project_memory_path(workspace, record)
    if mem_path.is_file():
        return record, mem_path, mem_path.read_text(encoding="utf-8")
    fallback = _fallback_memory_path(workspace, record.id)
    if fallback.is_file():
        return record, fallback, fallback.read_text(encoding="utf-8")
    return record, mem_path, ""


def write_project_memory(
    workspace: Path,
    project_id: str,
    content: str,
) -> tuple[ProjectRecord, Path, str]:
    record = get_project(workspace, project_id)
    if record is None:
        raise KeyError(project_id)
    mem_path = resolve_project_memory_path(workspace, record)
    normalized = content.replace("\r\n", "\n")
    try:
        _atomic_write_text(mem_path, normalized)
    except OSError:
        mem_path = _fallback_memory_path(workspace, record.id)
        _atomic_write_text(mem_path, normalized)
    return record, mem_path, normalized


def build_project_memory_prompt(
    workspace: Path,
    project_id: str,
    *,
    max_chars: int = 4000,
) -> str:
    """Build a prompt context section containing the project's shared memory."""
    if not project_id:
        return ""
    try:
        record, _path, content = read_project_memory(workspace, project_id)
    except KeyError:
        return ""
    cleaned = content.strip()
    lines = [
        f"## 当前项目工作区共享记忆（项目：{record.name}）",
        f"- 项目目录：`{record.root_path}`",
    ]
    if record.description:
        lines.append(f"- 项目说明：{record.description}")
    if cleaned and cleaned != _DEFAULT_MEMORY_TEMPLATE.strip():
        snippet = cleaned[:max_chars]
        if len(cleaned) > max_chars:
            snippet += "\n…（已截断）"
        lines.append("")
        lines.append(snippet)
    return "\n".join(lines)
