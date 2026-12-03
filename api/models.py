from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=20_000)
    sender_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float = Field(default=120.0, ge=1.0, le=300.0)
    mode: str = Field(default="balanced", pattern="^(fast|balanced|deep)$")
    media: list[str] = Field(default_factory=list, max_length=8)


class ChatResponse(BaseModel):
    request_id: str
    trace_id: str = ""
    session_id: str
    answer: str
    reasoning_content: str = ""
    elapsed_ms: int
    trace: list["ToolTraceItem"] = Field(default_factory=list)
    pending_confirmation: "PendingConfirmation | None" = None


class ToolTraceItem(BaseModel):
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    status: str = "succeeded"
    duration_ms: int = 0
    operation_id: str = ""


class PendingConfirmation(BaseModel):
    operation_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    created_at: str
    expires_at: str | None = None
    spec: dict[str, Any] = Field(default_factory=dict)


class OperationDecisionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    timeout_seconds: float = Field(default=120.0, ge=1.0, le=300.0)


class OperationDecideRequest(OperationDecisionRequest):
    decision: str = Field(pattern="^(confirm|cancel)$")


class ChatAttachment(BaseModel):
    path: str
    name: str
    media_type: str = ""
    is_image: bool = False
    url: str = ""


class SessionMessage(BaseModel):
    seq: int = 0
    role: str
    content: str
    reasoning_content: str = ""
    timestamp: str = ""
    media: list[ChatAttachment] = Field(default_factory=list)
    trace: list[ToolTraceItem] = Field(default_factory=list)


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[SessionMessage] = Field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None


class SessionSummary(BaseModel):
    session_id: str
    title: str
    preview: str = ""
    created_at: str
    updated_at: str
    message_count: int = 0
    pinned: bool = False
    project_id: str = ""


class SessionUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    pinned: bool | None = None
    project_id: str | None = Field(default=None, max_length=64)


class SessionTruncateRequest(BaseModel):
    from_seq: int = Field(ge=0)


class SessionTruncateResponse(BaseModel):
    session_id: str
    deleted_count: int


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary] = Field(default_factory=list)


class TaskStepSummary(BaseModel):
    seq: int
    kind: str
    status: str
    call_id: str = ""
    tool_name: str = ""
    operation_id: str = ""
    error: str = ""
    started_at: str = ""
    finished_at: str | None = None


class TaskRunSummary(BaseModel):
    trace_id: str
    session_id: str
    status: str
    phase: str
    iteration: int = 0
    tool_chain: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""
    created_at: str
    updated_at: str
    completed_at: str | None = None
    resumable: bool = False
    resume_reason: str = ""
    user_preview: str = ""


class TaskRunListResponse(BaseModel):
    tasks: list[TaskRunSummary] = Field(default_factory=list)


class TaskRunDetailResponse(TaskRunSummary):
    user_content: str
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    steps: list[TaskStepSummary] = Field(default_factory=list)


class TaskResumeResponse(BaseModel):
    task: TaskRunSummary
    response: ChatResponse


class KnowledgeDocument(BaseModel):
    id: str
    source_path: str
    title: str
    media_type: str
    chunk_count: int
    created_at: str = ""
    updated_at: str = ""
    vector_status: str = ""
    vector_error: str = ""


class KnowledgeDocumentListResponse(BaseModel):
    documents: list[KnowledgeDocument] = Field(default_factory=list)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class KnowledgeSearchHit(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    source_path: str
    heading: str = ""
    text: str
    score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    citation: str = ""


class KnowledgeSearchResponse(BaseModel):
    query: str
    total: int
    latency_ms: float
    hits: list[KnowledgeSearchHit] = Field(default_factory=list)


class SearchResult(BaseModel):
    session_id: str
    role: str
    content: str
    timestamp: str = ""
    message_id: str = ""


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult] = Field(default_factory=list)
    total: int = 0


class SessionCreateResponse(BaseModel):
    session: SessionSummary


class SessionDeleteResponse(BaseModel):
    deleted_session_id: str
    replacement_session: SessionSummary


class HealthResponse(BaseModel):
    status: str


class PromptTemplateItem(BaseModel):
    id: str
    title: str
    slash_command: str = ""
    category: str = "自定义"
    prompt: str
    mode: str = "balanced"
    is_builtin: bool = False
    created_at: str = ""
    updated_at: str = ""


class PromptTemplateCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=60)
    prompt: str = Field(min_length=1, max_length=4000)
    slash_command: str = Field(default="", max_length=24)
    category: str = Field(default="自定义", max_length=20)
    mode: str = Field(default="balanced", pattern="^(fast|balanced|deep)$")


class PromptTemplateListResponse(BaseModel):
    templates: list[PromptTemplateItem] = Field(default_factory=list)


class SessionForkRequest(BaseModel):
    up_to_seq: int | None = Field(default=None, ge=0)
    title: str | None = Field(default=None, max_length=80)


class SessionForkResponse(BaseModel):
    session: SessionSummary
    copied_messages: int


class SessionExportMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = ""
    reasoning: str = ""
    timestamp: str = ""
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)


class SessionExportBundle(BaseModel):
    version: int = 1
    session_id: str
    title: str = "新会话"
    exported_at: str
    messages: list[SessionExportMessage] = Field(default_factory=list)


class SessionImportRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    messages: list[SessionExportMessage] = Field(min_length=1, max_length=2000)


class SessionImportResponse(BaseModel):
    session: SessionSummary
    imported_messages: int = 0


class ToolUsageStat(BaseModel):
    name: str
    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    avg_duration_ms: float = 0.0


class SessionStatsResponse(BaseModel):
    session_id: str
    title: str = "新会话"
    pinned: bool = False
    forked_from: str = ""
    total_messages: int = 0
    user_messages: int = 0
    assistant_messages: int = 0
    total_chars: int = 0
    estimated_tokens: int = 0
    total_tool_calls: int = 0
    tool_success_rate: float = 100.0
    tools: list[ToolUsageStat] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


class MemoryItem(BaseModel):
    id: str
    layer: str
    section: str = ""
    content: str
    line_no: int = 0


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=500)
    layer: str = Field(default="memory", pattern="^(memory|pending)$")


class ProjectItem(BaseModel):
    id: str
    name: str
    root_path: str
    description: str = ""
    collapsed: bool = False
    session_count: int = 0
    memory_chars: int = 0
    created_at: str = ""
    updated_at: str = ""


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    root_path: str = Field(default="", max_length=400)
    description: str = Field(default="", max_length=300)
    create_if_missing: bool = True
    initial_memory: str = Field(default="", max_length=20000)


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    collapsed: bool | None = None


class ProjectListResponse(BaseModel):
    projects: list[ProjectItem] = Field(default_factory=list)


class ProjectMemoryResponse(BaseModel):
    project_id: str
    name: str
    root_path: str
    memory_path: str
    content: str = ""


class ProjectMemoryUpdateRequest(BaseModel):
    content: str = Field(max_length=50000)


class MemoryListResponse(BaseModel):
    items: list[MemoryItem] = Field(default_factory=list)

