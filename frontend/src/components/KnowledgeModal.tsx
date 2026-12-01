import { useState, type FormEvent } from "react";
import { FileText, Search, Trash2, Upload, X } from "lucide-react";
import { searchKnowledge } from "../api";
import type { KnowledgeDocument, KnowledgeSearchResponse } from "../types";

interface KnowledgeModalProps {
  open: boolean;
  apiKey: string;
  documents: KnowledgeDocument[];
  busy: boolean;
  onClose: () => void;
  onUpload: (file: File | undefined) => void;
  onDelete: (doc: KnowledgeDocument) => void;
}

export function KnowledgeModal({
  open,
  apiKey,
  documents,
  busy,
  onClose,
  onUpload,
  onDelete
}: KnowledgeModalProps) {
  const [tab, setTab] = useState<"docs" | "search">("docs");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [searchResult, setSearchResult] = useState<KnowledgeSearchResponse | null>(null);

  if (!open) return null;

  async function handleSearch(event: FormEvent) {
    event.preventDefault();
    const cleaned = query.trim();
    if (!cleaned || searching) return;
    setSearching(true);
    setSearchError("");
    try {
      const res = await searchKnowledge(cleaned, topK, apiKey);
      setSearchResult(res);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : "检索失败");
    } finally {
      setSearching(false);
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="dialog-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="kb-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <span className="eyebrow">KNOWLEDGE BASE</span>
            <h2 id="kb-modal-title">文档知识库管理（{documents.length}）</h2>
          </div>
          <button type="button" className="icon-close" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </div>

        <div className="kb-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "docs"}
            className={`kb-tab ${tab === "docs" ? "active" : ""}`}
            onClick={() => setTab("docs")}
          >
            <FileText size={14} />
            <span>文档列表 ({documents.length})</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "search"}
            className={`kb-tab ${tab === "search" ? "active" : ""}`}
            onClick={() => setTab("search")}
          >
            <Search size={14} />
            <span>检索调试 (RAG Playground)</span>
          </button>
        </div>

        {tab === "docs" ? (
          <>
            <div className="kb-toolbar">
              <p>上传的文本、代码或 PDF 将自动切分并建立 RAG 向量索引，供所有会话检索引用。</p>
              <label className={`primary-btn upload-label ${busy ? "disabled" : ""}`}>
                <Upload size={14} />
                <span>{busy ? "正在索引…" : "上传文档"}</span>
                <input
                  type="file"
                  accept=".txt,.md,.markdown,.json,.yaml,.yml,.toml,.py,.js,.ts,.tsx,.jsx,.csv,.pdf"
                  disabled={busy}
                  onChange={(event) => {
                    onUpload(event.target.files?.[0]);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
            </div>

            <div className="kb-list">
              {documents.length === 0 ? (
                <div className="kb-empty">暂无已索引文档。点击右上角“上传文档”开始构建个人知识库。</div>
              ) : (
                documents.map((doc) => (
                  <div className="kb-row" key={doc.id}>
                    <div className="kb-row-icon">
                      <FileText size={16} />
                    </div>
                    <div className="kb-row-info">
                      <strong title={doc.source_path}>{doc.title}</strong>
                      <small>
                        {doc.chunk_count} 个片段 · {doc.media_type} · 向量状态：{doc.vector_status || "ready"}
                      </small>
                    </div>
                    <button
                      type="button"
                      className="kb-delete-btn"
                      onClick={() => onDelete(doc)}
                      aria-label={`移除 ${doc.title}`}
                      title="移除文档"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </>
        ) : (
          <div className="kb-playground">
            <form className="kb-search-form" onSubmit={handleSearch}>
              <input
                type="text"
                className="kb-search-input"
                placeholder="输入问题或代码标识符（如 ResilientLLMProvider / 熔断策略）测试 RAG 命中…"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                disabled={searching}
              />
              <select
                className="kb-topk-select"
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
                disabled={searching}
                aria-label="返回条数"
              >
                <option value={3}>Top 3</option>
                <option value={5}>Top 5</option>
                <option value={10}>Top 10</option>
              </select>
              <button type="submit" className="primary-btn" disabled={searching || !query.trim()}>
                <Search size={14} />
                <span>{searching ? "检索中…" : "测试检索"}</span>
              </button>
            </form>

            {searchError && <div className="kb-empty">{searchError}</div>}

            {searchResult && (
              <>
                <div className="kb-search-meta">
                  <span>命中 {searchResult.total} 条片段</span>
                  <span>耗时 {searchResult.latency_ms} ms</span>
                </div>
                <div className="kb-list">
                  {searchResult.hits.length === 0 ? (
                    <div className="kb-empty">未命中相关片段，请尝试更换关键词或先上传文档。</div>
                  ) : (
                    searchResult.hits.map((hit, idx) => (
                      <article className="kb-hit-card" key={`${hit.chunk_id}-${idx}`}>
                        <div className="kb-hit-head">
                          <strong title={hit.source_path}>
                            #{idx + 1} {hit.title}
                            {hit.heading ? ` · ${hit.heading}` : ""}
                          </strong>
                          <div className="kb-hit-scores">
                            <span className="kb-score-pill primary">综合 {hit.score.toFixed(3)}</span>
                            <span className="kb-score-pill">关键词 {hit.keyword_score.toFixed(3)}</span>
                            {hit.semantic_score > 0 && (
                              <span className="kb-score-pill">语义 {hit.semantic_score.toFixed(3)}</span>
                            )}
                          </div>
                        </div>
                        <p className="kb-hit-text">{hit.text}</p>
                        {hit.citation && <small className="kb-hit-citation">{hit.citation}</small>}
                      </article>
                    ))
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
