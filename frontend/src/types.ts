export interface ToolTraceItem {
  call_id: string;
  name: string;
  arguments: Record<string, unknown>;
  result: string;
  status: string;
  duration_ms: number;
  operation_id: string;
}

export interface ChatAttachment {
  path: string;
  name: string;
  media_type: string;
  is_image: boolean;
  url: string;
}

export interface ConfirmationDetail {
  label: string;
  value: string;
}

export interface ConfirmationSpec {
  title?: string;
  summary?: string;
  severity?: "info" | "warning" | "danger";
  confirm_label?: string;
  cancel_label?: string;
  details?: ConfirmationDetail[];
}

export interface PendingConfirmation {
  operation_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  status: string;
  created_at: string;
  expires_at: string | null;
  spec?: ConfirmationSpec;
}

export interface ChatResponse {
  request_id: string;
  trace_id: string;
  session_id: string;
  answer: string;
  reasoning_content?: string;
  elapsed_ms: number;
  trace: ToolTraceItem[];
  pending_confirmation: PendingConfirmation | null;
}

export interface TaskRunSummary {
  trace_id: string;
  session_id: string;
  status: string;
  phase: string;
  iteration: number;
  tool_chain: Array<Record<string, unknown>>;
  error: string;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  resumable?: boolean;
  resume_reason?: string;
  user_preview?: string;
}

export interface TaskStep {
  seq: number;
  kind: string;
  status: string;
  call_id: string;
  tool_name: string;
  operation_id: string;
  error: string;
  started_at: string;
  finished_at: string | null;
}

export interface TaskRunDetail extends TaskRunSummary {
  user_content: string;
  checkpoint: Record<string, unknown>;
  steps?: TaskStep[];
}

export interface SessionMessage {
  seq?: number;
  role: "user" | "assistant";
  content: string;
  reasoning_content?: string;
  timestamp: string;
  media?: ChatAttachment[];
  trace: ToolTraceItem[];
}

export interface SessionHistoryResponse {
  session_id: string;
  messages: SessionMessage[];
  pending_confirmation: PendingConfirmation | null;
}

export interface SessionSummary {
  session_id: string;
  title: string;
  preview: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  pinned?: boolean;
  project_id?: string;
}

export interface ProjectItem {
  id: string;
  name: string;
  root_path: string;
  description: string;
  collapsed: boolean;
  session_count: number;
  memory_chars: number;
  created_at: string;
  updated_at: string;
}

export interface ProjectMemoryResponse {
  project_id: string;
  name: string;
  root_path: string;
  memory_path: string;
  content: string;
}

export interface SessionListResponse {
  sessions: SessionSummary[];
}

export interface SessionCreateResponse {
  session: SessionSummary;
}

export interface SessionDeleteResponse {
  deleted_session_id: string;
  replacement_session: SessionSummary;
}

export interface SessionTruncateResponse {
  session_id: string;
  deleted_count: number;
}

export interface ModelUsageItem {
  model: string;
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

export interface UsageSummary extends Omit<ModelUsageItem, "model"> {
  by_model: ModelUsageItem[];
  today_cost_usd?: number;
  daily_budget_usd?: number;
}

export interface RuntimeMetrics {
  llm: {
    max_concurrency?: number;
    in_flight?: number;
    peak_in_flight?: number;
    total_requests?: number;
    circuit_state?: string;
    fallback_calls?: number;
    cache_entries?: number;
    cache_hits?: number;
    coalesced_hits?: number;
    avg_latency_ms?: number;
    p95_latency_ms?: number;
  };
  reliability: Record<string, number>;
}

export interface BenchmarkReportResponse {
  available: boolean;
  report: {
    generated_at: string;
    total_duration_ms: number;
    rag: Record<string, number>;
    multi_agent: Record<string, number>;
    llm_resilience: Record<string, number>;
    sandbox: Record<string, number>;
    tool_routing: Record<string, number>;
  } | null;
}

export interface ABComparisonResponse {
  available: boolean;
  report: {
    generated_at: string;
    total_duration_ms: number;
    experiments: {
      rag_code_accuracy: {
        before: Record<string, number>;
        after: Record<string, number>;
        delta: Record<string, number>;
      };
      rag_query_cache_speed: {
        before: Record<string, number>;
        after: Record<string, number>;
        delta: Record<string, number>;
      };
      multi_agent_speedup: {
        before: Record<string, number>;
        after: Record<string, number>;
        delta: Record<string, number>;
      };
      llm_high_concurrency: {
        before: Record<string, number>;
        after: Record<string, number>;
        delta: Record<string, number>;
      };
      security_and_sandbox: {
        attack_cases: number;
        before: Record<string, number>;
        after: Record<string, number>;
        delta: Record<string, number>;
      };
    };
  } | null;
}

export interface KnowledgeDocument {
  id: string;
  source_path: string;
  title: string;
  media_type: string;
  chunk_count: number;
  created_at: string;
  updated_at: string;
  vector_status: string;
  vector_error: string;
}

export interface SearchResult {
  session_id: string;
  role: string;
  content: string;
  timestamp: string;
  message_id: string;
}

export interface SearchResponse {
  query: string;
  results: SearchResult[];
  total: number;
}

export interface PromptTemplate {
  id: string;
  title: string;
  slash_command: string;
  category: string;
  prompt: string;
  mode: "fast" | "balanced" | "deep";
  is_builtin: boolean;
  created_at: string;
  updated_at: string;
}

export interface MemoryItem {
  id: string;
  layer: "memory" | "pending";
  section: string;
  content: string;
  line_no: number;
}

export interface KnowledgeSearchHit {
  chunk_id: string;
  document_id: string;
  title: string;
  source_path: string;
  heading: string;
  text: string;
  score: number;
  semantic_score: number;
  keyword_score: number;
  citation: string;
}

export interface KnowledgeSearchResponse {
  query: string;
  total: number;
  latency_ms: number;
  hits: KnowledgeSearchHit[];
}

export interface SessionExportMessage {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  timestamp?: string;
  tool_trace?: Record<string, unknown>[];
}

export interface SessionExportBundle {
  version: number;
  session_id: string;
  title: string;
  exported_at: string;
  messages: SessionExportMessage[];
}

export interface SessionImportResponse {
  session: SessionSummary;
  imported_messages: number;
}

export interface ToolUsageStat {
  name: string;
  calls: number;
  succeeded: number;
  failed: number;
  avg_duration_ms: number;
}

export interface SessionStatsResponse {
  session_id: string;
  title: string;
  pinned: boolean;
  forked_from: string;
  total_messages: number;
  user_messages: number;
  assistant_messages: number;
  total_chars: number;
  estimated_tokens: number;
  total_tool_calls: number;
  tool_success_rate: number;
  tools: ToolUsageStat[];
  created_at: string;
  updated_at: string;
}

export interface ChatMessage extends SessionMessage {
  id: string;
  elapsedMs?: number;
  traceId?: string;
  streamStatus?: string;
  isThinking?: boolean;
}

export interface ChatStreamEvent {
  type:
    | "turn_started"
    | "model_started"
    | "thinking_started"
    | "thinking_delta"
    | "answer_started"
    | "answer_delta"
    | "answer_reset"
    | "tool_started"
    | "tool_finished"
    | "ping"
    | "turn_finished"
    | "error";
  iteration?: number;
  delta?: string;
  elapsed_ms?: number;
  call_id?: string;
  name?: string;
  arguments?: Record<string, unknown>;
  result?: string;
  status?: string;
  duration_ms?: number;
  operation_id?: string;
  trace_id?: string;
  message?: string;
  response?: ChatResponse;
}
