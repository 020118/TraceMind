import { useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Command,
  Download,
  MessageSquare,
  Moon,
  Plus,
  Search,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  X
} from "lucide-react";
import type { PromptTemplate, SessionSummary } from "../types";

interface CommandPaletteProps {
  open: boolean;
  theme: "light" | "dark";
  sessions: SessionSummary[];
  templates: PromptTemplate[];
  canExport: boolean;
  onClose: () => void;
  onNewSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onToggleTheme: () => void;
  onOpenKnowledge: () => void;
  onOpenSettings: () => void;
  onExportMarkdown: () => void;
  onApplyTemplate: (template: PromptTemplate) => void;
  onCreateTemplate: (payload: {
    title: string;
    prompt: string;
    slash_command: string;
    mode: "fast" | "balanced" | "deep";
  }) => Promise<void>;
  onDeleteTemplate: (templateId: string) => Promise<void>;
}

export function CommandPalette({
  open,
  theme,
  sessions,
  templates,
  canExport,
  onClose,
  onNewSession,
  onSelectSession,
  onToggleTheme,
  onOpenKnowledge,
  onOpenSettings,
  onExportMarkdown,
  onApplyTemplate,
  onCreateTemplate,
  onDeleteTemplate
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [creating, setCreating] = useState(false);
  const [title, setTitle] = useState("");
  const [slash, setSlash] = useState("");
  const [mode, setMode] = useState<"fast" | "balanced" | "deep">("balanced");
  const [prompt, setPrompt] = useState("");
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setCreating(false);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const q = query.trim().toLowerCase();

  const filteredTemplates = useMemo(() => {
    if (!q) return templates;
    return templates.filter(
      (t) =>
        t.title.toLowerCase().includes(q) ||
        t.slash_command.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q) ||
        t.prompt.toLowerCase().includes(q)
    );
  }, [templates, q]);

  const filteredSessions = useMemo(() => {
    const list = q
      ? sessions.filter((s) => (s.title || "").toLowerCase().includes(q))
      : sessions;
    return list.slice(0, 6);
  }, [sessions, q]);

  const actions = useMemo(
    () =>
      [
        {
          id: "new",
          label: "新建空白会话",
          hint: "/new",
          icon: <Plus size={14} />,
          run: () => {
            onNewSession();
            onClose();
          }
        },
        {
          id: "theme",
          label: theme === "dark" ? "切换到浅色主题" : "切换到深色主题",
          hint: "/theme",
          icon: theme === "dark" ? <Sun size={14} /> : <Moon size={14} />,
          run: () => {
            onToggleTheme();
            onClose();
          }
        },
        {
          id: "kb",
          label: "打开知识库管理",
          hint: "/kb",
          icon: <BookOpen size={14} />,
          run: () => {
            onOpenKnowledge();
            onClose();
          }
        },
        {
          id: "settings",
          label: "打开系统设置与用量",
          hint: "/settings",
          icon: <Settings size={14} />,
          run: () => {
            onOpenSettings();
            onClose();
          }
        },
        ...(canExport
          ? [
              {
                id: "export",
                label: "导出当前对话为 Markdown",
                hint: "/export",
                icon: <Download size={14} />,
                run: () => {
                  onExportMarkdown();
                  onClose();
                }
              }
            ]
          : [])
      ].filter((a) => !q || a.label.toLowerCase().includes(q) || a.hint.includes(q)),
    [
      q,
      theme,
      canExport,
      onNewSession,
      onToggleTheme,
      onOpenKnowledge,
      onOpenSettings,
      onExportMarkdown,
      onClose
    ]
  );

  if (!open) return null;

  async function handleSaveTemplate() {
    if (!title.trim() || !prompt.trim() || saving) return;
    setSaving(true);
    try {
      await onCreateTemplate({
        title: title.trim(),
        prompt: prompt.trim(),
        slash_command: slash.trim(),
        mode
      });
      setTitle("");
      setSlash("");
      setPrompt("");
      setMode("balanced");
      setCreating(false);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="cmdk-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="快捷命令与工作流模板"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="cmdk-search-row">
          <Search size={15} />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索命令、/斜杠工作流模板或历史会话…"
          />
          <button
            type="button"
            className="cmdk-new-tpl-btn"
            onClick={() => setCreating((v) => !v)}
          >
            <Plus size={13} /> {creating ? "返回列表" : "新建模板"}
          </button>
          <button type="button" className="icon-close-btn" onClick={onClose} aria-label="关闭">
            <X size={15} />
          </button>
        </div>

        {creating ? (
          <div className="cmdk-create-form">
            <div className="cmdk-form-grid">
              <label>
                <span>模板名称</span>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="例如：周报自动整理"
                />
              </label>
              <label>
                <span>斜杠指令（可选）</span>
                <input
                  type="text"
                  value={slash}
                  onChange={(e) => setSlash(e.target.value)}
                  placeholder="/weekly"
                />
              </label>
              <label>
                <span>推荐档位</span>
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value as "fast" | "balanced" | "deep")}
                >
                  <option value="fast">极速</option>
                  <option value="balanced">均衡</option>
                  <option value="deep">深度思考</option>
                </select>
              </label>
            </div>
            <label className="cmdk-prompt-field">
              <span>工作流提示词</span>
              <textarea
                rows={4}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="输入可复用的提示词模板..."
              />
            </label>
            <div className="cmdk-form-actions">
              <button type="button" className="cancel-button" onClick={() => setCreating(false)}>
                取消
              </button>
              <button
                type="button"
                className="primary-button"
                disabled={!title.trim() || !prompt.trim() || saving}
                onClick={() => void handleSaveTemplate()}
              >
                {saving ? "保存中…" : "保存模板"}
              </button>
            </div>
          </div>
        ) : (
          <div className="cmdk-body">
            {filteredTemplates.length > 0 && (
              <div className="cmdk-section">
                <div className="cmdk-section-title">
                  <Sparkles size={12} /> 工作流模板
                </div>
                {filteredTemplates.map((tpl) => (
                  <div key={tpl.id} className="cmdk-item-row">
                    <button
                      type="button"
                      className="cmdk-item"
                      onClick={() => {
                        onApplyTemplate(tpl);
                        onClose();
                      }}
                    >
                      <span className="cmdk-item-main">
                        <strong>{tpl.title}</strong>
                        <small>{tpl.category} · {tpl.mode}</small>
                      </span>
                      {tpl.slash_command && <code>{tpl.slash_command}</code>}
                    </button>
                    {!tpl.is_builtin && (
                      <button
                        type="button"
                        className="cmdk-delete-btn"
                        title="删除自定义模板"
                        onClick={() => void onDeleteTemplate(tpl.id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            {actions.length > 0 && (
              <div className="cmdk-section">
                <div className="cmdk-section-title">
                  <Command size={12} /> 快捷操作
                </div>
                {actions.map((act) => (
                  <button key={act.id} type="button" className="cmdk-item" onClick={act.run}>
                    <span className="cmdk-item-main">
                      {act.icon}
                      <strong>{act.label}</strong>
                    </span>
                    <code>{act.hint}</code>
                  </button>
                ))}
              </div>
            )}

            {filteredSessions.length > 0 && (
              <div className="cmdk-section">
                <div className="cmdk-section-title">
                  <MessageSquare size={12} /> 快速切换会话
                </div>
                {filteredSessions.map((s) => (
                  <button
                    key={s.session_id}
                    type="button"
                    className="cmdk-item"
                    onClick={() => {
                      onSelectSession(s.session_id);
                      onClose();
                    }}
                  >
                    <span className="cmdk-item-main">
                      <strong>{s.title || "新会话"}</strong>
                    </span>
                    <small>{s.message_count} 条</small>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
