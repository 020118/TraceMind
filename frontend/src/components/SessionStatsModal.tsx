import { useEffect, useState } from "react";
import { BarChart2, GitBranch, X } from "lucide-react";
import { getSessionStats } from "../api";
import type { SessionStatsResponse } from "../types";
import { toolLabel } from "./ThinkingBlock";

interface SessionStatsModalProps {
  open: boolean;
  sessionId: string;
  apiKey: string;
  onClose: () => void;
}

export function SessionStatsModal({
  open,
  sessionId,
  apiKey,
  onClose
}: SessionStatsModalProps) {
  const [stats, setStats] = useState<SessionStatsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open || !sessionId) return;
    let cancelled = false;
    setLoading(true);
    setError("");
    getSessionStats(sessionId, apiKey)
      .then((data) => {
        if (!cancelled) setStats(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "加载统计失败");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, sessionId, apiKey]);

  if (!open) return null;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="dialog-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="session-stats-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <span className="eyebrow">SESSION ANALYTICS</span>
            <h2 id="session-stats-title">
              <BarChart2 size={17} style={{ verticalAlign: "-3px", marginRight: 6 }} />
              {stats?.title || "会话统计分析"}
            </h2>
          </div>
          <button type="button" className="icon-close" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </div>

        <div className="telemetry-body">
          {loading && <div className="telemetry-empty">正在聚合会话指标…</div>}
          {error && <div className="telemetry-empty">{error}</div>}
          {!loading && !error && stats && (
            <>
              <div className="telemetry-kpis">
                <div className="telemetry-kpi">
                  <span>消息总数</span>
                  <strong>{stats.total_messages}</strong>
                  <small>
                    用户 {stats.user_messages} · 助手 {stats.assistant_messages}
                  </small>
                </div>
                <div className="telemetry-kpi">
                  <span>估算 Token</span>
                  <strong>{stats.estimated_tokens.toLocaleString()}</strong>
                  <small>{stats.total_chars.toLocaleString()} 字符</small>
                </div>
                <div className="telemetry-kpi">
                  <span>工具调用</span>
                  <strong>{stats.total_tool_calls}</strong>
                  <small>{stats.tools.length} 种工具</small>
                </div>
                <div className="telemetry-kpi">
                  <span>工具成功率</span>
                  <strong>{stats.tool_success_rate.toFixed(1)}%</strong>
                  <small>{stats.pinned ? "已置顶会话" : "普通会话"}</small>
                </div>
              </div>

              {stats.forked_from && (
                <div className="telemetry-empty" style={{ padding: "10px 14px" }}>
                  <GitBranch size={14} />
                  <span>此会话由分支源 `{stats.forked_from}` 分叉创建</span>
                </div>
              )}

              {stats.tools.length > 0 ? (
                <div className="ab-table-wrap">
                  <table className="ab-table">
                    <thead>
                      <tr>
                        <th>工具名称</th>
                        <th>调用次数</th>
                        <th>成功 / 失败</th>
                        <th>平均耗时</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stats.tools.map((tool) => (
                        <tr key={tool.name}>
                          <td>
                            <strong>{toolLabel(tool.name)}</strong>
                          </td>
                          <td>{tool.calls}</td>
                          <td>
                            {tool.succeeded} / {tool.failed}
                          </td>
                          <td>{tool.avg_duration_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="telemetry-empty">当前会话尚未触发任何工具调用。</div>
              )}
            </>
          )}
        </div>
      </section>
    </div>
  );
}
