"""Read/Add/Forget helper for TraceMind's Markdown-backed personal memory files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

_LAYER_FILES: dict[str, str] = {
    "memory": "MEMORY.md",
    "pending": "PENDING.md",
}


def _memory_dir(workspace: Path) -> Path:
    path = Path(workspace).expanduser().resolve() / "memory"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _item_id(layer: str, line_no: int, text: str) -> str:
    raw = f"{layer}:{line_no}:{text.strip()}".encode("utf-8")
    return f"mem_{hashlib.sha1(raw).hexdigest()[:12]}"


def _is_bullet_or_fact(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#") or stripped.startswith("<!--"):
        return False
    return True


def list_memory_items(
    workspace: Path,
    *,
    query: str = "",
    layer: str | None = None,
) -> list[dict[str, Any]]:
    """Return structured personal memory entries from MEMORY.md and PENDING.md."""
    mem_dir = _memory_dir(workspace)
    q = (query or "").strip().lower()
    layers = [layer] if layer in _LAYER_FILES else ["memory", "pending"]
    items: list[dict[str, Any]] = []

    for lyr in layers:
        fpath = mem_dir / _LAYER_FILES[lyr]
        if not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        current_section = "长期画像" if lyr == "memory" else "近期事实"
        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                if heading:
                    current_section = heading
                continue
            if not _is_bullet_or_fact(raw_line):
                continue
            text = stripped.lstrip("-*• ").strip()
            if not text:
                continue
            if q and q not in text.lower() and q not in current_section.lower():
                continue
            items.append(
                {
                    "id": _item_id(lyr, idx, text),
                    "layer": lyr,
                    "section": current_section,
                    "content": text,
                    "line_no": idx,
                }
            )
    return items


def add_memory_item(
    workspace: Path,
    *,
    content: str,
    layer: str = "memory",
) -> dict[str, Any]:
    """Append a user-authored personal memory fact to MEMORY.md or PENDING.md."""
    clean = " ".join((content or "").split()).strip()[:500]
    if not clean:
        raise ValueError("记忆内容不能为空")
    lyr = layer if layer in _LAYER_FILES else "memory"
    fpath = _memory_dir(workspace) / _LAYER_FILES[lyr]
    existing = fpath.read_text(encoding="utf-8", errors="replace") if fpath.is_file() else ""
    lines = existing.splitlines()
    bullet = f"- {clean}"
    lines.append(bullet)
    tmp_path = fpath.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_path.replace(fpath)
    line_no = len(lines)
    return {
        "id": _item_id(lyr, line_no, clean),
        "layer": lyr,
        "section": "长期画像" if lyr == "memory" else "近期事实",
        "content": clean,
        "line_no": line_no,
    }


def delete_memory_item(workspace: Path, item_id: str) -> bool:
    """Remove a specific personal memory line by its deterministic item_id."""
    mem_dir = _memory_dir(workspace)
    for lyr, filename in _LAYER_FILES.items():
        fpath = mem_dir / filename
        if not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, raw_line in enumerate(lines, start=1):
            if not _is_bullet_or_fact(raw_line):
                continue
            text = raw_line.strip().lstrip("-*• ").strip()
            if _item_id(lyr, idx, text) == item_id:
                del lines[idx - 1]
                tmp_path = fpath.with_suffix(".md.tmp")
                body = ("\n".join(lines) + "\n") if lines else ""
                tmp_path.write_text(body, encoding="utf-8")
                tmp_path.replace(fpath)
                return True
    return False
