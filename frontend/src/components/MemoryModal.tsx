import { useEffect, useState } from "react";
import { Brain, Plus, Search, Trash2, X } from "lucide-react";
import { addMemory, deleteMemory, listMemories } from "../api";
import type { MemoryItem } from "../types";

interface MemoryModalProps {
  open: boolean;
  apiKey: string;
  onClose: () => void;
}

export function MemoryModal({ open, apiKey, onClose }: MemoryModalProps) {
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [query, setQuery] = useState("");
  const [newContent, setNewContent] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function refresh(search = query) {
    setBusy(true);
    setError("");
    try {
      const res = await listMemories(apiKey, search);
      setItems(res.items);
    } catch (e) {
      setError(e instanceof Error ? e.message : "加载个人记忆失败");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (open) void refresh("");
  }, [open, apiKey]);

  if (!open) return null;

  async function handleAdd() {
    const clean = newContent.trim();
    if (!clean || busy) return;
    setBusy(true);
    try {
      await addMemory(clean, "memory", apiKey);
      setNewContent("");
      await refresh(query);
    } catch (e) {
      setError(e instanceof Error ? e.message : "新增记忆失败");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(item: MemoryItem) {
    if (busy) return;
    setBusy(true);
    try {
      await deleteMemory(item.id, apiKey);
      setItems((prev) => prev.filter((x) => x.id !== item.id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "删除记忆失败");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="dialog-modal"
        role="dialog"
        aria-modal="true"
        aria-label="个人记忆管理"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="dialog-header">
          <div>
            <span className="eyebrow">PERSONAL MEMORY INSPECTOR</span>
            <h2>个人记忆管理</h2>
          </div>
          <button type="button" className="icon-close-btn" onClick={onClose} aria-label="关闭">
            <X size={16} />
          </button>
        </header>

        <div className="dialog-body" style={{ display: "grid", gap: "12px" }}>
          {error && <div className="error-banner">{error}</div>}

          <div className="session-search">
            <Search size={14} />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                void refresh(e.target.value);
              }}
              placeholder="搜索 TraceMind 记住的偏好或事实…"
            />
          </div>

          <div style={{ display: "flex", gap: "8px" }}>
            <input
              type="text"
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void handleAdd();
              }}
              placeholder="手动教给 TraceMind 一条长期记忆（如：回复代码时优先用中文注释）"
              style={{
                flex: 1,
                height: "36px",
                padding: "0 12px",
                borderRadius: "10px",
                border: "1px solid var(--line)",
                background: "var(--surface)",
                fontSize: "12.5px"
              }}
            />
            <button
              type="button"
              className="primary-btn"
              disabled={!newContent.trim() || busy}
              onClick={() => void handleAdd()}
              style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}
            >
              <Plus size={14} /> 添加
            </button>
          </div>

          <div className="kb-list">
            {items.length === 0 ? (
              <div className="telemetry-empty">
                <Brain size={16} />
                <span>当前还没有个人记忆条目，对话中透露偏好或上方手动添加后将显示在这里。</span>
              </div>
            ) : (
              items.map((item) => (
                <div key={item.id} className="kb-row">
                  <div className="kb-row-info">
                    <strong>{item.content}</strong>
                    <small>
                      {item.layer === "memory" ? "长期画像 (MEMORY.md)" : "待整合 (PENDING.md)"} ·{" "}
                      {item.section}
                    </small>
                  </div>
                  <button
                    type="button"
                    className="kb-delete-btn"
                    title="遗忘此条记忆"
                    onClick={() => void handleDelete(item)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
