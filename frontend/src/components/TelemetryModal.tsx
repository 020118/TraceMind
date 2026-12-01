import { useEffect, useState } from "react";
import { Activity, ArrowRight, Cpu, Play, RefreshCw, ShieldCheck, X, Zap } from "lucide-react";
import {
  getABReport,
  getBenchmarkReport,
  getRuntimeMetrics,
  runABBenchmark,
  runBenchmark
} from "../api";
import type {
  ABComparisonResponse,
  BenchmarkReportResponse,
  RuntimeMetrics,
  UsageSummary
} from "../types";

interface TelemetryModalProps {
  open: boolean;
  apiKey: string;
  usage: UsageSummary | null;
  onClose: () => void;
}

export function TelemetryModal({ open, apiKey, usage, onClose }: TelemetryModalProps) {
  const [metrics, setMetrics] = useState<RuntimeMetrics | null>(null);
  const [bench, setBench] = useState<BenchmarkReportResponse | null>(null);
  const [ab, setAb] = useState<ABComparisonResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [runningBench, setRunningBench] = useState(false);
  const [runningAb, setRunningAb] = useState(false);
  const [error, setError] = useState("");

  async function refreshAll() {
    setLoading(true);
    setError("");
    try {
      const [m, b, a] = await Promise.all([
        getRuntimeMetrics(apiKey).catch(() => null),
        getBenchmarkReport(apiKey).catch(() => null),
        getABReport(apiKey).catch(() => null)
      ]);
      if (m) setMetrics(m);
      if (b) setBench(b);
      if (a) setAb(a);
    } catch (e) {
      setError(e instanceof Error ? e.message : "加载遥测数据失败");
    } finally {
      setLoading(false);
    }
  }

  async function handleRunBenchmark() {
    if (runningBench) return;
    setRunningBench(true);
    setError("");
    try {
      const res = await runBenchmark(apiKey);
      setBench(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "实时评测运行失败");
    } finally {
      setRunningBench(false);
    }
  }

  async function handleRunAB() {
    if (runningAb) return;
    setRunningAb(true);
    setError("");
    try {
      const res = await runABBenchmark(apiKey);
      setAb(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "A/B 对比评测运行失败");
    } finally {
      setRunningAb(false);
    }
  }

  useEffect(() => {
    if (open) void refreshAll();
  }, [open, apiKey]);

  if (!open) return null;

  const llm = metrics?.llm || {};
  const circuit = (llm.circuit_state || "closed").toUpperCase();
  const report = bench?.report;
  const todayCost = usage?.today_cost_usd ?? 0;
  const budget = usage?.daily_budget_usd ?? 0;
  const budgetPct = budget > 0 ? Math.min(100, Math.round((todayCost / budget) * 100)) : 0;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="dialog-modal telemetry-modal"
        role="dialog"
        aria-modal="true"
        aria-label="性能监控与量化评测仪表盘"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="dialog-header">
          <div>
            <span className="eyebrow">OBSERVABILITY & BENCHMARKS</span>
            <h2>性能监控与量化评测</h2>
          </div>
          <div className="telemetry-header-actions">
            <button
              type="button"
              className="ghost-btn"
              onClick={() => void refreshAll()}
              disabled={loading}
            >
              <RefreshCw size={13} className={loading ? "spin" : ""} /> 刷新
            </button>
            <button
              type="button"
              className="icon-close-btn"
              onClick={onClose}
              aria-label="关闭"
            >
              <X size={16} />
            </button>
          </div>
        </header>

        <div className="dialog-body telemetry-body">
          {error && <div className="error-banner">{error}</div>}

          <section className="telemetry-section">
            <div className="telemetry-section-head">
              <strong>
                <Cpu size={14} /> LLM 高并发弹性池实时状态
              </strong>
              <span className={`circuit-pill ${circuit.toLowerCase()}`}>
                熔断器: {circuit}
              </span>
            </div>
            <div className="telemetry-grid">
              <div className="metric-card">
                <span>当前 / 峰值并发</span>
                <strong>
                  {llm.in_flight ?? 0} / {llm.peak_in_flight ?? 0}
                </strong>
                <small>上限 {llm.max_concurrency ?? 12}</small>
              </div>
              <div className="metric-card">
                <span>P95 / 平均延迟</span>
                <strong>{llm.p95_latency_ms ?? 0} ms</strong>
                <small>均值 {llm.avg_latency_ms ?? 0} ms</small>
              </div>
              <div className="metric-card">
                <span>缓存 / 请求合并命中</span>
                <strong>
                  {(llm.cache_hits ?? 0) + (llm.coalesced_hits ?? 0)}
                </strong>
                <small>
                  缓存 {llm.cache_hits ?? 0} · 合并 {llm.coalesced_hits ?? 0}
                </small>
              </div>
              <div className="metric-card">
                <span>总调用 / 自动转移</span>
                <strong>{llm.total_requests ?? 0}</strong>
                <small>Failover {llm.fallback_calls ?? 0} 次</small>
              </div>
            </div>
          </section>

          {usage && (
            <section className="telemetry-section">
              <div className="telemetry-section-head">
                <strong>
                  <Zap size={14} /> 费用与每日预算护栏
                </strong>
                <small>
                  今日 ${todayCost.toFixed(4)}
                  {budget > 0 ? ` / 预算 $${budget.toFixed(2)} (${budgetPct}%)` : "（未设上限）"}
                </small>
              </div>
              {budget > 0 && (
                <div className="budget-bar">
                  <div
                    className={`budget-bar-fill ${budgetPct >= 90 ? "danger" : ""}`}
                    style={{ width: `${budgetPct}%` }}
                  />
                </div>
              )}
            </section>
          )}

          <section className="telemetry-section">
            <div className="telemetry-section-head">
              <strong>
                <ShieldCheck size={14} /> 5 维量化评测成绩单
              </strong>
              <button
                type="button"
                className="primary-btn"
                onClick={() => void handleRunBenchmark()}
                disabled={runningBench}
              >
                <Play size={12} /> {runningBench ? "评测运行中…" : "运行实时评测"}
              </button>
            </div>

            {report ? (
              <div className="bench-cards">
                <div className="bench-card">
                  <span>RAG 检索准确率</span>
                  <strong>{((report.rag?.recall_at_5 ?? 0) * 100).toFixed(1)}%</strong>
                  <small>
                    MRR {(report.rag?.mrr ?? 0).toFixed(3)} · 缓存加速{" "}
                    {report.rag?.cache_speedup_x ?? 1}x
                  </small>
                </div>
                <div className="bench-card">
                  <span>多 Agent 并行加速</span>
                  <strong>{report.multi_agent?.speedup_x ?? 1}x</strong>
                  <small>
                    效率 {report.multi_agent?.parallel_efficiency_pct ?? 0}% ·{" "}
                    {report.multi_agent?.parallel_wall_ms ?? 0} ms
                  </small>
                </div>
                <div className="bench-card">
                  <span>高并发吞吐</span>
                  <strong>{report.llm_resilience?.throughput_rps ?? 0} req/s</strong>
                  <small>
                    节省上游 {report.llm_resilience?.upstream_saved_pct ?? 0}% · Failover{" "}
                    {((report.llm_resilience?.failover_success_rate ?? 0) * 100).toFixed(0)}%
                  </small>
                </div>
                <div className="bench-card">
                  <span>沙箱安全 F1</span>
                  <strong>{(report.sandbox?.security_f1 ?? 0).toFixed(3)}</strong>
                  <small>
                    拦截 {((report.sandbox?.attack_block_rate ?? 0) * 100).toFixed(0)}% · 执行{" "}
                    {report.sandbox?.exec_p50_ms ?? 0} ms
                  </small>
                </div>
                <div className="bench-card">
                  <span>工具路由 Top-1</span>
                  <strong>{((report.tool_routing?.top1_accuracy ?? 0) * 100).toFixed(1)}%</strong>
                  <small>
                    P95 {report.tool_routing?.p95_latency_ms ?? 0} ms ·{" "}
                    {report.tool_routing?.registered_tools ?? 0} 工具
                  </small>
                </div>
                <div className="bench-card">
                  <span>评测生成时间</span>
                  <strong>{report.total_duration_ms} ms</strong>
                  <small>{report.generated_at}</small>
                </div>
              </div>
            ) : (
              <div className="telemetry-empty">
                <Activity size={18} />
                <span>暂无本地评测报告，点击右上角「运行实时评测」立即生成量化指标。</span>
              </div>
            )}
          </section>

          <section className="telemetry-section">
            <div className="telemetry-section-head">
              <strong>
                <ArrowRight size={14} /> 改进前后（Before vs After）A/B 对比
              </strong>
              <button
                type="button"
                className="ghost-btn"
                onClick={() => void handleRunAB()}
                disabled={runningAb}
              >
                <Play size={12} /> {runningAb ? "A/B 对比中…" : "运行 A/B 对比"}
              </button>
            </div>
            {ab?.report ? (
              <div className="ab-table-wrap">
                <table className="ab-table">
                  <thead>
                    <tr>
                      <th>优化维度</th>
                      <th>改进前 (Before)</th>
                      <th>改进后 (After)</th>
                      <th>量化提升</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>RAG 代码检索 Recall@1</td>
                      <td>{(ab.report.experiments.rag_code_accuracy.before.recall_at_1 * 100).toFixed(1)}%</td>
                      <td><strong>{(ab.report.experiments.rag_code_accuracy.after.recall_at_1 * 100).toFixed(1)}%</strong></td>
                      <td className="ab-lift">+{ab.report.experiments.rag_code_accuracy.delta.recall_at_1_pp} pp</td>
                    </tr>
                    <tr>
                      <td>RAG 重复查询总耗时</td>
                      <td>{ab.report.experiments.rag_query_cache_speed.before.total_wall_ms} ms</td>
                      <td><strong>{ab.report.experiments.rag_query_cache_speed.after.total_wall_ms} ms</strong></td>
                      <td className="ab-lift">{ab.report.experiments.rag_query_cache_speed.delta.wall_speedup_x}x 加速</td>
                    </tr>
                    <tr>
                      <td>多 Agent 4 任务并行</td>
                      <td>{ab.report.experiments.multi_agent_speedup.before.wall_ms} ms</td>
                      <td><strong>{ab.report.experiments.multi_agent_speedup.after.wall_ms} ms</strong></td>
                      <td className="ab-lift">{ab.report.experiments.multi_agent_speedup.delta.speedup_x}x 加速</td>
                    </tr>
                    <tr>
                      <td>高并发 LLM 去重 / 宕机存活</td>
                      <td>{ab.report.experiments.llm_high_concurrency.before.burst_upstream_calls} 次 / 0%</td>
                      <td><strong>{ab.report.experiments.llm_high_concurrency.after.burst_upstream_calls} 次 / 100%</strong></td>
                      <td className="ab-lift">省 {ab.report.experiments.llm_high_concurrency.delta.upstream_calls_saved_pct}%</td>
                    </tr>
                    <tr>
                      <td>安全与沙箱逃逸拦截</td>
                      <td>{(ab.report.experiments.security_and_sandbox.before.block_rate * 100).toFixed(0)}%</td>
                      <td><strong>{(ab.report.experiments.security_and_sandbox.after.block_rate * 100).toFixed(0)}%</strong></td>
                      <td className="ab-lift">+{ab.report.experiments.security_and_sandbox.delta.block_rate_lift_pp} pp</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="telemetry-empty">
                <Activity size={18} />
                <span>点击「运行 A/B 对比」查看改进前后的同场对照量化数据。</span>
              </div>
            )}
          </section>
        </div>
      </section>
    </div>
  );
}
