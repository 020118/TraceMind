import { useEffect, useState, type FormEvent } from "react";
import { Brain, FolderPlus, Save, X } from "lucide-react";
import { createProject, getProjectMemory, updateProjectMemory } from "../api";
import type { ProjectItem, ProjectMemoryResponse } from "../types";

interface ProjectModalProps {
  open: boolean;
  mode: "create" | "memory";
  project: ProjectItem | null;
  apiKey: string;
  onClose: () => void;
  onCreated: (project: ProjectItem) => void;
  onMemorySaved: () => void;
}

export function ProjectModal({
  open,
  mode,
  project,
  apiKey,
  onClose,
  onCreated,
  onMemorySaved
}: ProjectModalProps) {
  const [name, setName] = useState("");
  const [rootPath, setRootPath] = useState("");
  const [description, setDescription] = useState("");
  const [createIfMissing, setCreateIfMissing] = useState(true);
  const [initialMemory, setInitialMemory] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const [memoryData, setMemoryData] = useState<ProjectMemoryResponse | null>(null);
  const [memoryDraft, setMemoryDraft] = useState("");
  const [loadingMemory, setLoadingMemory] = useState(false);
  const [savedTip, setSavedTip] = useState("");

  useEffect(() => {
    if (!open) return;
    setError("");
    setSavedTip("");
    if (mode === "create") {
      setName("");
      setRootPath("");
      setDescription("");
      setCreateIfMissing(true);
      setInitialMemory("");
      return;
    }
    if (mode === "memory" && project) {
      let cancelled = false;
      setLoadingMemory(true);
      getProjectMemory(project.id, apiKey)
        .then((res) => {
          if (!cancelled) {
            setMemoryData(res);
            setMemoryDraft(res.content);
          }
        })
        .catch((err) => {
          if (!cancelled) setError(err instanceof Error ? err.message : "加载项目共享记忆失败");
        })
        .finally(() => {
          if (!cancelled) setLoadingMemory(false);
        });
      return () => {
        cancelled = true;
      };
    }
  }, [open, mode, project, apiKey]);

  if (!open) return null;

  async function handleCreateSubmit(event: FormEvent) {
    event.preventDefault();
    if (!name.trim() || saving) return;
    setSaving(true);
    setError("");
    try {
      const created = await createProject(
        {
          name: name.trim(),
          root_path: rootPath.trim(),
          description: description.trim(),
          create_if_missing: createIfMissing,
          initial_memory: initialMemory.trim()
        },
        apiKey
      );
      onCreated(created);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "创建项目工作区失败");
    } finally {
      setSaving(false);
    }
  }

  async function handleMemorySave(event: FormEvent) {
    event.preventDefault();
    if (!project || saving) return;
    setSaving(true);
    setError("");
    setSavedTip("");
    try {
      const updated = await updateProjectMemory(project.id, memoryDraft, apiKey);
      setMemoryData(updated);
      setSavedTip("已保存，该项目下所有会话将立即共享此记忆。");
      onMemorySaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存项目共享记忆失败");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="dialog-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="project-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <span className="eyebrow">
              {mode === "create" ? "NEW WORKSPACE" : "PROJECT SHARED MEMORY"}
            </span>
            <h2 id="project-modal-title">
              {mode === "create" ? (
                <>
                  <FolderPlus size={17} style={{ verticalAlign: "-3px", marginRight: 6 }} />
                  新建 / 关联项目工作区
                </>
              ) : (
                <>
                  <Brain size={17} style={{ verticalAlign: "-3px", marginRight: 6 }} />
                  {project?.name || "项目"} · 共享记忆
                </>
              )}
            </h2>
          </div>
          <button type="button" className="icon-close" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </div>

        {mode === "create" ? (
          <form className="project-form" onSubmit={handleCreateSubmit}>
            <label className="project-field">
              <span>项目名称 *</span>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="例如：TraceMind 后端 / 个人博客"
                required
                autoFocus
              />
            </label>

            <label className="project-field">
              <span>项目文件夹路径（留空则在工作区自动创建）</span>
              <input
                type="text"
                value={rootPath}
                onChange={(e) => setRootPath(e.target.value)}
                placeholder="例如：/Users/mac/ai应用/myAgent 或 my-new-project"
              />
            </label>

            <label className="project-checkbox">
              <input
                type="checkbox"
                checked={createIfMissing}
                onChange={(e) => setCreateIfMissing(e.target.checked)}
              />
              <span>文件夹不存在时自动创建目录</span>
            </label>

            <label className="project-field">
              <span>项目简介（可选）</span>
              <input
                type="text"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="技术栈、目标或备注…"
              />
            </label>

            <label className="project-field">
              <span>初始项目共享记忆（可选，Markdown）</span>
              <textarea
                rows={4}
                value={initialMemory}
                onChange={(e) => setInitialMemory(e.target.value)}
                placeholder="- 技术栈：FastAPI + React + TypeScript&#10;- 测试命令：make test"
              />
            </label>

            {error && <div className="kb-empty">{error}</div>}

            <div className="project-form-actions">
              <button type="button" className="secondary-btn" onClick={onClose}>
                取消
              </button>
              <button type="submit" className="primary-btn" disabled={saving || !name.trim()}>
                <FolderPlus size={14} />
                <span>{saving ? "创建中…" : "创建项目"}</span>
              </button>
            </div>
          </form>
        ) : (
          <form className="project-form" onSubmit={handleMemorySave}>
            <div className="project-memory-hint">
              <div>
                <strong>项目目录：</strong>
                <code>{memoryData?.root_path || project?.root_path}</code>
              </div>
              {memoryData?.memory_path && (
                <div>
                  <strong>记忆文件：</strong>
                  <code>{memoryData.memory_path}</code>
                </div>
              )}
              <small>
                同一项目下的所有会话共享此记忆；每个会话仍独立保留各自的对话上下文与滚动摘要，互不污染。
              </small>
            </div>

            {loadingMemory ? (
              <div className="telemetry-empty">正在读取项目共享记忆…</div>
            ) : (
              <textarea
                className="project-memory-editor"
                rows={12}
                value={memoryDraft}
                onChange={(e) => setMemoryDraft(e.target.value)}
                placeholder="# 项目共享记忆&#10;- 架构约定…&#10;- 关键决策…"
              />
            )}

            {error && <div className="kb-empty">{error}</div>}
            {savedTip && <div className="project-saved-tip">{savedTip}</div>}

            <div className="project-form-actions">
              <button type="button" className="secondary-btn" onClick={onClose}>
                关闭
              </button>
              <button type="submit" className="primary-btn" disabled={saving || loadingMemory}>
                <Save size={14} />
                <span>{saving ? "保存中…" : "保存共享记忆"}</span>
              </button>
            </div>
          </form>
        )}
      </section>
    </div>
  );
}
