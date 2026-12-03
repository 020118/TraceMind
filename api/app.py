"""FastAPI entry point for the TraceMind HTTP service."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import secrets
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agent.runtime import AgentRuntime
from agent.looping.resume import ResumeBlockedError, build_resume_plan
from api.governance import (
    SlidingWindowRateLimiter,
    cleanup_expired_attachments,
    evaluate_daily_budget,
    parse_float_env,
    parse_int_env,
)
from agent.reliability.journal import (
    PENDING_CONFIRMATION,
    TASK_CANCELLED,
    TASK_FAILED,
    TASK_INTERRUPTED,
    TASK_NEEDS_REVIEW,
)
from api.memory_inspector import add_memory_item, delete_memory_item, list_memory_items
from api.projects import (
    create_project as create_project_record,
    delete_project as delete_project_record,
    get_project as get_project_record,
    list_projects as list_project_records,
    read_project_memory,
    update_project as update_project_record,
    write_project_memory,
)
from api.models import (
    ChatAttachment,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    KnowledgeSearchHit,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    MemoryCreateRequest,
    MemoryItem,
    MemoryListResponse,
    OperationDecideRequest,
    OperationDecisionRequest,
    PendingConfirmation,
    ProjectCreateRequest,
    ProjectItem,
    ProjectListResponse,
    ProjectMemoryResponse,
    ProjectMemoryUpdateRequest,
    ProjectUpdateRequest,
    PromptTemplateCreateRequest,
    PromptTemplateItem,
    PromptTemplateListResponse,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionExportBundle,
    SessionExportMessage,
    SessionForkRequest,
    SessionForkResponse,
    SessionHistoryResponse,
    SessionImportRequest,
    SessionImportResponse,
    SessionListResponse,
    SessionMessage,
    SessionStatsResponse,
    SessionSummary,
    SessionTruncateRequest,
    SessionTruncateResponse,
    SessionUpdateRequest,
    TaskRunDetailResponse,
    TaskRunListResponse,
    TaskRunSummary,
    TaskResumeResponse,
    TaskStepSummary,
    ToolUsageStat,
    ToolTraceItem,
    KnowledgeDocument,
    KnowledgeDocumentListResponse,
    SearchResponse,
    SearchResult,
)
from api.templates_store import PromptTemplateStore

RuntimeFactory = Callable[[], Any]


def _flatten_trace(metadata: dict[str, Any] | None) -> list[ToolTraceItem]:
    trace: list[ToolTraceItem] = []
    for group in (metadata or {}).get("tool_chain", []) or []:
        for call in group.get("calls", []) or []:
            trace.append(
                ToolTraceItem(
                    call_id=str(call.get("call_id", "")),
                    name=str(call.get("name", "unknown")),
                    arguments=dict(call.get("arguments") or {}),
                    result=str(call.get("result", "")),
                    status=str(call.get("status", "succeeded")),
                    duration_ms=max(0, int(call.get("duration_ms", 0) or 0)),
                    operation_id=str(call.get("operation_id", "")),
                )
            )
    return trace


def _reliability_store(runtime: Any) -> Any:
    store = getattr(runtime, "reliability_store", None)
    if store is not None:
        return store
    loop = getattr(runtime, "agent_loop", None)
    return getattr(loop, "reliability", None)


def _pending_for_session(runtime: Any, session_id: str) -> PendingConfirmation | None:
    store = _reliability_store(runtime)
    if store is None:
        return None
    record = store.get_pending_operation(f"api:{session_id}")
    if record is None:
        return None
    return PendingConfirmation(
        operation_id=record.operation_id,
        tool_name=record.tool_name,
        arguments=dict(record.arguments),
        status=record.status,
        created_at=record.created_at,
        expires_at=record.expires_at,
        spec=dict(getattr(record, "spec", None) or {}),
    )


def _safe_attachment_segment(value: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", str(value or "").strip())
    return clean.strip(".") or "default"


def _attachment_from_path(workspace: Path | None, raw_path: str) -> ChatAttachment:
    text = str(raw_path or "").strip()
    path_obj = Path(text)
    name = path_obj.name or text
    mime, _ = mimetypes.guess_type(name)
    media_type = mime or "application/octet-stream"
    is_image = media_type.startswith("image/")
    rel_path = text
    url = ""
    if workspace is not None and text:
        root = workspace.expanduser().resolve()
        candidate = (root / path_obj).resolve() if not path_obj.is_absolute() else path_obj.resolve()
        try:
            rel = candidate.relative_to(root)
            rel_path = rel.as_posix()
            parts = rel.parts
            if len(parts) == 3 and parts[0] == "chat_attachments":
                url = f"/v1/chat/attachments/{parts[1]}/{parts[2]}"
        except ValueError:
            pass
    return ChatAttachment(
        path=rel_path,
        name=name,
        media_type=media_type,
        is_image=is_image,
        url=url,
    )


def _chat_response(
    *, runtime: Any, request_id: str, session_id: str, outbound: Any, started: float
) -> ChatResponse:
    metadata = getattr(outbound, "metadata", None) or {}
    return ChatResponse(
        request_id=request_id,
        trace_id=str(metadata.get("trace_id", "")),
        session_id=session_id,
        answer=outbound.content,
        reasoning_content=str(metadata.get("reasoning_content", "") or ""),
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        trace=_flatten_trace(metadata),
        pending_confirmation=_pending_for_session(runtime, session_id),
    )


def _task_summary(record: Any, store: Any | None = None) -> TaskRunSummary:
    resumable = False
    resume_reason = ""
    if store is not None:
        try:
            plan = build_resume_plan(store.list_turn_steps(record.trace_id))
            resumable = plan.resumable
            resume_reason = plan.reason
        except Exception:
            resume_reason = "无法读取任务步骤"
    return TaskRunSummary(
        trace_id=record.trace_id,
        session_id=record.session_key.split(":", 1)[-1],
        status=record.status,
        phase=record.phase,
        iteration=record.iteration,
        tool_chain=list(record.tool_chain),
        error=record.error,
        created_at=record.created_at,
        updated_at=record.updated_at,
        completed_at=record.completed_at,
        resumable=resumable,
        resume_reason=resume_reason,
        user_preview=(record.user_content or "")[:300],
    )


def _task_step(step: Any) -> TaskStepSummary:
    return TaskStepSummary(
        seq=step.seq,
        kind=step.kind,
        status=step.status,
        call_id=step.call_id,
        tool_name=step.tool_name,
        operation_id=step.operation_id,
        error=step.error,
        started_at=step.started_at,
        finished_at=step.finished_at,
    )


def _knowledge_document(document: Any) -> KnowledgeDocument:
    return KnowledgeDocument(
        id=document.id,
        source_path=document.source_path,
        title=document.title,
        media_type=document.media_type,
        chunk_count=document.chunk_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
        vector_status=document.vector_status,
        vector_error=document.vector_error,
    )


def _dashboard_sessions(manager: Any) -> list[dict[str, Any]]:
    """Return dashboard sessions while exposing at most one blank session per project."""
    sessions = manager.list_dashboard_sessions(channel="api", limit=200)
    result: list[dict[str, Any]] = []
    blank_seen_by_project: set[str] = set()
    for item in sessions:
        if int(item.get("message_count", 0) or 0) == 0:
            pid = str(item.get("project_id") or "")
            if pid in blank_seen_by_project:
                continue
            blank_seen_by_project.add(pid)
        result.append(item)
    return result


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def create_app(
    *,
    runtime_factory: RuntimeFactory | None = None,
    config_path: str | None = None,
) -> FastAPI:
    """Create an application; dependency injection keeps API tests offline."""

    resolved_config = config_path or os.environ.get("AGENT_CONFIG", "config.toml")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = (
            runtime_factory()
            if runtime_factory is not None
            else AgentRuntime.from_config_path(
                resolved_config,
                enable_console=False,
                enable_telegram=_env_flag("AGENT_ENABLE_TELEGRAM"),
                enable_proactive=_env_flag("AGENT_ENABLE_PROACTIVE"),
            )
        )
        app.state.runtime = runtime
        await runtime.start()
        workspace = getattr(runtime, "workspace", None)
        if workspace is not None:
            cleanup_expired_attachments(Path(workspace))
            app.state.template_store = PromptTemplateStore(
                Path(workspace) / ".agent_state" / "prompt_templates.db"
            )
        else:
            app.state.template_store = None
        try:
            yield
        finally:
            if getattr(app.state, "template_store", None) is not None:
                app.state.template_store.close()
            await runtime.stop()

    application = FastAPI(
        title="TraceMind API",
        description="HTTP interface for the asynchronous personal Agent runtime.",
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = [
        item.strip()
        for item in os.environ.get(
            "AGENT_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost,https://localhost,capacitor://localhost",
        ).split(",")
        if item.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    rate_limiter = SlidingWindowRateLimiter(
        max_requests=parse_int_env("AGENT_RATE_LIMIT_RPM", 60),
        window_seconds=60.0,
    )

    async def verify_api_key(x_api_key: str = Header(default="")) -> None:
        expected = os.environ.get("AGENT_API_KEY", "").strip()
        if expected and not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
            )

    async def enforce_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        api_key_hdr = request.headers.get("X-API-Key", "")
        key = f"{client_host}:{api_key_hdr[:8]}"
        allowed, retry_after = rate_limiter.check(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"请求过于频繁，请在 {retry_after} 秒后重试。",
                headers={"Retry-After": str(retry_after)},
            )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get(
        "/v1/usage",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def usage(request: Request) -> dict[str, Any]:
        """Return persisted model call, token and estimated cost totals."""
        store = _reliability_store(request.app.state.runtime)
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Usage store is unavailable",
            )
        summary = store.model_usage_summary()
        if hasattr(store, "today_cost_usd"):
            summary["today_cost_usd"] = store.today_cost_usd()
        summary["daily_budget_usd"] = parse_float_env("AGENT_DAILY_BUDGET_USD", 0.0)
        return summary

    @application.get(
        "/v1/metrics/runtime",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def runtime_metrics(request: Request) -> dict[str, Any]:
        """Return live concurrency, circuit breaker, cache and journal telemetry."""
        runtime = request.app.state.runtime
        resilience = getattr(runtime, "llm_resilience", None)
        store = _reliability_store(runtime)
        return {
            "llm": resilience.metrics() if resilience is not None else {},
            "reliability": store.stats() if store is not None and hasattr(store, "stats") else {},
        }

    @application.get(
        "/v1/eval/report",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_eval_report() -> dict[str, Any]:
        """Return the latest persisted quantitative benchmark report if available."""
        report_path = Path("eval/results/benchmark_report.json")
        if not report_path.is_file():
            return {"available": False, "report": None}
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return {"available": True, "report": data}
        except Exception:
            return {"available": False, "report": None}

    @application.post(
        "/v1/eval/run",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def run_eval_benchmark() -> dict[str, Any]:
        """Execute the offline quantitative benchmark suite on demand."""
        try:
            from eval.benchmark_suite import render_benchmark_markdown, run_full_benchmark
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="Benchmark suite module is not installed",
            ) from exc
        report = await run_full_benchmark()
        out_dir = Path("eval/results")
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "benchmark_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (out_dir / "benchmark_report.md").write_text(
                render_benchmark_markdown(report),
                encoding="utf-8",
            )
        except OSError:
            pass
        return {"available": True, "report": report}

    @application.get(
        "/v1/eval/ab",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_ab_eval_report() -> dict[str, Any]:
        """Return the latest Before-vs-After (A/B) comparison report."""
        report_path = Path("eval/results/ab_comparison_report.json")
        if not report_path.is_file():
            return {"available": False, "report": None}
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return {"available": True, "report": data}
        except Exception:
            return {"available": False, "report": None}

    @application.post(
        "/v1/eval/ab/run",
        tags=["system"],
        dependencies=[Depends(verify_api_key)],
    )
    async def run_ab_eval_benchmark() -> dict[str, Any]:
        """Run the Before-vs-After A/B comparison suite on demand."""
        try:
            from eval.ab_comparison_eval import render_ab_markdown, run_ab_comparison
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="A/B benchmark module is not installed",
            ) from exc
        report = await run_ab_comparison()
        out_dir = Path("eval/results")
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "ab_comparison_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (out_dir / "ab_comparison_report.md").write_text(
                render_ab_markdown(report),
                encoding="utf-8",
            )
        except OSError:
            pass
        return {"available": True, "report": report}

    @application.get(
        "/v1/templates",
        response_model=PromptTemplateListResponse,
        tags=["templates"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_templates(request: Request) -> PromptTemplateListResponse:
        store = getattr(request.app.state, "template_store", None)
        if store is None:
            return PromptTemplateListResponse(templates=[])
        return PromptTemplateListResponse(
            templates=[PromptTemplateItem(**item) for item in store.list_templates()]
        )

    @application.post(
        "/v1/templates",
        response_model=PromptTemplateItem,
        tags=["templates"],
        dependencies=[Depends(verify_api_key)],
    )
    async def create_template(
        payload: PromptTemplateCreateRequest,
        request: Request,
    ) -> PromptTemplateItem:
        store = getattr(request.app.state, "template_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Template store is unavailable")
        try:
            created = store.create_template(
                title=payload.title,
                prompt=payload.prompt,
                slash_command=payload.slash_command,
                category=payload.category,
                mode=payload.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PromptTemplateItem(**created)

    @application.delete(
        "/v1/templates/{template_id}",
        tags=["templates"],
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_template(
        template_id: str,
        request: Request,
    ) -> dict[str, Any]:
        store = getattr(request.app.state, "template_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Template store is unavailable")
        if not store.delete_template(template_id):
            raise HTTPException(status_code=404, detail="Template not found")
        return {"deleted_template_id": template_id}

    @application.get(
        "/v1/memory/items",
        response_model=MemoryListResponse,
        tags=["memory"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_memory_items(
        request: Request,
        q: str = "",
        layer: str | None = None,
    ) -> MemoryListResponse:
        workspace = getattr(request.app.state.runtime, "workspace", None)
        if workspace is None:
            return MemoryListResponse(items=[])
        items = list_memory_items(Path(workspace), query=q, layer=layer)
        return MemoryListResponse(items=[MemoryItem(**it) for it in items])

    @application.post(
        "/v1/memory/items",
        response_model=MemoryItem,
        tags=["memory"],
        dependencies=[Depends(verify_api_key)],
    )
    async def create_memory_item(
        payload: MemoryCreateRequest,
        request: Request,
    ) -> MemoryItem:
        workspace = getattr(request.app.state.runtime, "workspace", None)
        if workspace is None:
            raise HTTPException(status_code=503, detail="Workspace is unavailable")
        try:
            created = add_memory_item(
                Path(workspace), content=payload.content, layer=payload.layer
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return MemoryItem(**created)

    @application.delete(
        "/v1/memory/items/{item_id}",
        tags=["memory"],
        dependencies=[Depends(verify_api_key)],
    )
    async def remove_memory_item(
        item_id: str,
        request: Request,
    ) -> dict[str, Any]:
        workspace = getattr(request.app.state.runtime, "workspace", None)
        if workspace is None:
            raise HTTPException(status_code=503, detail="Workspace is unavailable")
        if not delete_memory_item(Path(workspace), item_id):
            raise HTTPException(status_code=404, detail="Memory item not found")
        return {"deleted_memory_id": item_id}

    def _project_to_item(workspace: Path, rec: Any, counts: dict[str, int]) -> ProjectItem:
        try:
            _r, _p, content = read_project_memory(workspace, rec.id)
            mem_chars = len(content.strip())
        except KeyError:
            mem_chars = 0
        return ProjectItem(
            id=rec.id,
            name=rec.name,
            root_path=rec.root_path,
            description=rec.description,
            collapsed=rec.collapsed,
            session_count=counts.get(rec.id, 0),
            memory_chars=mem_chars,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )

    def _project_session_counts(request: Request) -> dict[str, int]:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None or not hasattr(manager, "list_dashboard_sessions"):
            return {}
        counts: dict[str, int] = {}
        for item in _dashboard_sessions(manager):
            pid = str(item.get("project_id") or "")
            if pid:
                counts[pid] = counts.get(pid, 0) + 1
        return counts

    @application.get(
        "/v1/projects",
        response_model=ProjectListResponse,
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_projects_endpoint(request: Request) -> ProjectListResponse:
        workspace = Path(request.app.state.runtime.workspace)
        counts = _project_session_counts(request)
        items = [
            _project_to_item(workspace, rec, counts)
            for rec in list_project_records(workspace)
        ]
        return ProjectListResponse(projects=items)

    @application.post(
        "/v1/projects",
        response_model=ProjectItem,
        status_code=status.HTTP_201_CREATED,
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def create_project_endpoint(
        payload: ProjectCreateRequest,
        request: Request,
    ) -> ProjectItem:
        workspace = Path(request.app.state.runtime.workspace)
        try:
            rec = create_project_record(
                workspace,
                name=payload.name,
                root_path=payload.root_path,
                description=payload.description,
                create_if_missing=payload.create_if_missing,
                initial_memory=payload.initial_memory,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _project_to_item(workspace, rec, _project_session_counts(request))

    @application.patch(
        "/v1/projects/{project_id}",
        response_model=ProjectItem,
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def update_project_endpoint(
        project_id: str,
        payload: ProjectUpdateRequest,
        request: Request,
    ) -> ProjectItem:
        workspace = Path(request.app.state.runtime.workspace)
        try:
            rec = update_project_record(
                workspace,
                project_id,
                name=payload.name,
                description=payload.description,
                collapsed=payload.collapsed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail="项目工作区不存在")
        return _project_to_item(workspace, rec, _project_session_counts(request))

    @application.delete(
        "/v1/projects/{project_id}",
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_project_endpoint(
        project_id: str,
        request: Request,
    ) -> dict[str, Any]:
        workspace = Path(request.app.state.runtime.workspace)
        if not delete_project_record(workspace, project_id):
            raise HTTPException(status_code=404, detail="项目工作区不存在")
        manager = getattr(request.app.state.runtime, "session_manager", None)
        unbound = 0
        if manager is not None and hasattr(manager, "list_dashboard_sessions"):
            for item in manager.list_dashboard_sessions(channel="api", limit=200):
                if str(item.get("project_id") or "") == project_id:
                    manager.update_session_metadata(
                        f"api:{item['session_id']}",
                        project_id="",
                    )
                    unbound += 1
        return {"deleted_project_id": project_id, "unbound_sessions": unbound}

    @application.get(
        "/v1/projects/{project_id}/memory",
        response_model=ProjectMemoryResponse,
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_project_memory_endpoint(
        project_id: str,
        request: Request,
    ) -> ProjectMemoryResponse:
        workspace = Path(request.app.state.runtime.workspace)
        try:
            rec, mem_path, content = read_project_memory(workspace, project_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="项目工作区不存在")
        return ProjectMemoryResponse(
            project_id=rec.id,
            name=rec.name,
            root_path=rec.root_path,
            memory_path=str(mem_path),
            content=content,
        )

    @application.put(
        "/v1/projects/{project_id}/memory",
        response_model=ProjectMemoryResponse,
        tags=["projects"],
        dependencies=[Depends(verify_api_key)],
    )
    async def update_project_memory_endpoint(
        project_id: str,
        payload: ProjectMemoryUpdateRequest,
        request: Request,
    ) -> ProjectMemoryResponse:
        workspace = Path(request.app.state.runtime.workspace)
        try:
            rec, mem_path, content = write_project_memory(
                workspace,
                project_id,
                payload.content,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="项目工作区不存在")
        return ProjectMemoryResponse(
            project_id=rec.id,
            name=rec.name,
            root_path=rec.root_path,
            memory_path=str(mem_path),
            content=content,
        )

    @application.get("/ready", tags=["system"])
    async def ready(request: Request) -> dict[str, Any]:
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent runtime is not initialized",
            )
        snapshot = runtime.status()
        if not snapshot.get("ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=snapshot,
            )
        return snapshot

    @application.get(
        "/v1/rag/metrics",
        tags=["rag"],
        dependencies=[Depends(verify_api_key)],
    )
    async def rag_metrics(request: Request, limit: int = 500) -> dict[str, Any]:
        runtime = request.app.state.runtime
        service = getattr(runtime, "rag_service", None)
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service is unavailable",
            )
        return service.retrieval_metrics(max(1, min(limit, 5000)))

    @application.get(
        "/v1/knowledge/documents",
        response_model=KnowledgeDocumentListResponse,
        tags=["rag"],
        dependencies=[Depends(verify_api_key)],
    )
    async def knowledge_documents(request: Request) -> KnowledgeDocumentListResponse:
        service = getattr(request.app.state.runtime, "rag_service", None)
        if service is None:
            raise HTTPException(status_code=503, detail="RAG service is unavailable")
        return KnowledgeDocumentListResponse(
            documents=[_knowledge_document(item) for item in service.list_documents()]
        )

    @application.post(
        "/v1/knowledge/upload",
        response_model=KnowledgeDocument,
        tags=["rag"],
        dependencies=[Depends(verify_api_key)],
    )
    async def upload_knowledge(
        request: Request,
        file: UploadFile = File(...),
        index: bool = Form(True),
    ) -> KnowledgeDocument:
        service = getattr(request.app.state.runtime, "rag_service", None)
        if service is None:
            raise HTTPException(status_code=503, detail="RAG service is unavailable")
        raw_name = Path(file.filename or "upload").name
        if not raw_name or raw_name in {".", ".."}:
            raise HTTPException(status_code=400, detail="文件名无效")
        if len(raw_name) > 160:
            raise HTTPException(status_code=400, detail="文件名不能超过 160 个字符")
        suffix = Path(raw_name).suffix.lower()
        allowed = {".txt", ".md", ".markdown", ".json", ".yaml", ".yml", ".toml", ".py", ".js", ".ts", ".tsx", ".jsx", ".csv", ".pdf"}
        if suffix not in allowed:
            raise HTTPException(status_code=400, detail="暂不支持该文件类型，请上传文本、代码或 PDF")
        upload_dir = Path(request.app.state.runtime.workspace) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / raw_name
        if target.exists():
            target = upload_dir / f"{target.stem}-{uuid.uuid4().hex[:8]}{target.suffix}"
        size = 0
        try:
            with target.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 20 * 1024 * 1024:
                        raise HTTPException(status_code=413, detail="单个文件不能超过 20 MB")
                    handle.write(chunk)
            if index:
                document = await service.ingest_file(target.relative_to(service.workspace).as_posix())
            else:
                raise HTTPException(status_code=400, detail="当前上传接口必须建立索引")
            stored = service.store.get_document(document.document_id)
            if stored is None:
                raise HTTPException(status_code=500, detail="知识库索引写入后无法读取文档")
            return _knowledge_document(stored)
        except HTTPException:
            target.unlink(missing_ok=True)
            raise
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"文件处理失败：{exc}") from exc

    @application.delete(
        "/v1/knowledge/documents/{document_id}",
        tags=["rag"],
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_knowledge_document(document_id: str, request: Request) -> dict[str, Any]:
        service = getattr(request.app.state.runtime, "rag_service", None)
        if service is None or not hasattr(service, "delete_document"):
            raise HTTPException(status_code=503, detail="RAG service is unavailable")
        if not service.delete_document(document_id):
            raise HTTPException(status_code=404, detail="知识库文档不存在")
        return {"deleted_document_id": document_id}

    @application.post(
        "/v1/knowledge/search",
        response_model=KnowledgeSearchResponse,
        tags=["rag"],
        dependencies=[Depends(verify_api_key)],
    )
    async def search_knowledge(
        payload: KnowledgeSearchRequest,
        request: Request,
    ) -> KnowledgeSearchResponse:
        service = getattr(request.app.state.runtime, "rag_service", None)
        if service is None or not hasattr(service, "search"):
            raise HTTPException(status_code=503, detail="RAG service is unavailable")
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="检索关键词不能为空")
        started = time.perf_counter()
        raw_hits = await service.search(query, top_k=payload.top_k)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        hits = [
            KnowledgeSearchHit(
                chunk_id=str(getattr(hit.chunk, "id", "")),
                document_id=str(getattr(hit.document, "id", "")),
                title=str(getattr(hit.document, "title", "")),
                source_path=str(getattr(hit.document, "source_path", "")),
                heading=str(getattr(hit.chunk, "heading", "") or ""),
                text=str(getattr(hit.chunk, "text", "")),
                score=round(float(getattr(hit, "score", 0.0)), 4),
                semantic_score=round(float(getattr(hit, "semantic_score", 0.0)), 4),
                keyword_score=round(float(getattr(hit, "keyword_score", 0.0)), 4),
                citation=str(getattr(hit, "citation", "")),
            )
            for hit in raw_hits
        ]
        return KnowledgeSearchResponse(
            query=query,
            total=len(hits),
            latency_ms=elapsed_ms,
            hits=hits,
        )

    @application.get(
        "/v1/search",
        response_model=SearchResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def search_sessions(request: Request, q: str = Query(min_length=1, max_length=200), limit: int = 20) -> SearchResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None or not hasattr(manager, "search_messages"):
            raise HTTPException(status_code=503, detail="Session store is unavailable")
        rows, total = manager.search_messages(q, channel="api", limit=max(1, min(limit, 50)))
        return SearchResponse(
            query=q,
            total=total,
            results=[SearchResult(**row) for row in rows],
        )

    @application.post(
        "/v1/chat/attachments",
        response_model=ChatAttachment,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def upload_chat_attachment(
        request: Request,
        file: UploadFile = File(...),
        session_id: str = Form("default"),
    ) -> ChatAttachment:
        workspace = Path(request.app.state.runtime.workspace).expanduser().resolve()
        raw_name = Path(file.filename or "attachment").name
        if not raw_name or raw_name in {".", ".."}:
            raise HTTPException(status_code=400, detail="文件名无效")
        if len(raw_name) > 160:
            raise HTTPException(status_code=400, detail="文件名不能超过 160 个字符")
        suffix = Path(raw_name).suffix.lower()
        allowed = {
            ".png", ".jpg", ".jpeg", ".webp", ".gif",
            ".txt", ".md", ".markdown", ".json", ".yaml", ".yml", ".toml",
            ".py", ".js", ".ts", ".tsx", ".jsx", ".csv", ".pdf",
        }
        if suffix not in allowed:
            raise HTTPException(status_code=400, detail="暂不支持该附件类型，请上传图片、文本、代码或 PDF")
        safe_session = _safe_attachment_segment(session_id)
        attach_dir = workspace / "chat_attachments" / safe_session
        attach_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = _safe_attachment_segment(Path(raw_name).stem)[:80]
        stored_name = f"{safe_stem}-{uuid.uuid4().hex[:8]}{suffix}"
        target = attach_dir / stored_name
        size = 0
        try:
            with target.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 15 * 1024 * 1024:
                        raise HTTPException(status_code=413, detail="单个附件不能超过 15 MB")
                    handle.write(chunk)
        except HTTPException:
            target.unlink(missing_ok=True)
            raise
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"附件保存失败：{exc}") from exc

        rel = target.relative_to(workspace).as_posix()
        mime, _ = mimetypes.guess_type(raw_name)
        media_type = mime or file.content_type or "application/octet-stream"
        return ChatAttachment(
            path=rel,
            name=raw_name,
            media_type=media_type,
            is_image=media_type.startswith("image/"),
            url=f"/v1/chat/attachments/{safe_session}/{stored_name}",
        )

    @application.get(
        "/v1/chat/attachments/{session_dir}/{filename}",
        tags=["chat"],
    )
    async def get_chat_attachment(
        session_dir: str,
        filename: str,
        request: Request,
    ) -> FileResponse:
        workspace = Path(request.app.state.runtime.workspace).expanduser().resolve()
        base = (workspace / "chat_attachments").resolve()
        candidate = (base / session_dir / filename).resolve()
        if not candidate.is_file() or not candidate.is_relative_to(base):
            raise HTTPException(status_code=404, detail="Attachment not found")
        return FileResponse(candidate)

    @application.post(
        "/v1/chat",
        response_model=ChatResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        runtime = request.app.state.runtime
        if not runtime.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent runtime is not ready",
            )

        effective_mode, should_block, today_cost, budget_limit = evaluate_daily_budget(
            _reliability_store(runtime),
            requested_mode=payload.mode,
        )
        if should_block:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"今日模型费用已达预算上限（${today_cost:.4f} / ${budget_limit:.4f}）。",
            )

        started = time.perf_counter()
        try:
            request_kwargs: dict[str, Any] = {
                "session_id": payload.session_id,
                "sender_id": payload.sender_id,
                "content": payload.message,
                "timeout": payload.timeout_seconds,
            }
            if effective_mode != "balanced":
                request_kwargs["mode"] = effective_mode
            if payload.media:
                request_kwargs["media"] = list(payload.media)
            request_id, outbound = await runtime.api_channel.request(**request_kwargs)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Agent response timeout",
            ) from exc

        return _chat_response(
            runtime=runtime,
            request_id=request_id,
            session_id=payload.session_id,
            outbound=outbound,
            started=started,
        )

    @application.get(
        "/v1/sessions",
        response_model=SessionListResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_sessions(request: Request) -> SessionListResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            return SessionListResponse()
        return SessionListResponse(
            sessions=[
                SessionSummary(**item)
                for item in _dashboard_sessions(manager)
            ]
        )

    @application.get(
        "/v1/sessions/{session_id}/tasks",
        response_model=TaskRunListResponse,
        tags=["tasks"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_tasks(
        session_id: str,
        request: Request,
        limit: int = 50,
    ) -> TaskRunListResponse:
        store = _reliability_store(request.app.state.runtime)
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Task journal is unavailable",
            )
        records = store.list_task_runs(
            session_key=f"api:{session_id}",
            limit=max(1, min(limit, 500)),
        )
        return TaskRunListResponse(
            tasks=[_task_summary(record, store) for record in records]
        )

    @application.get(
        "/v1/tasks/{trace_id}",
        response_model=TaskRunDetailResponse,
        tags=["tasks"],
        dependencies=[Depends(verify_api_key)],
    )
    async def task_detail(
        trace_id: str,
        request: Request,
        session_id: str = Query(min_length=1, max_length=128),
    ) -> TaskRunDetailResponse:
        store = _reliability_store(request.app.state.runtime)
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Task journal is unavailable",
            )
        record = store.get_task_run(trace_id)
        if record is None or record.session_key != f"api:{session_id}":
            raise HTTPException(status_code=404, detail="Task trace not found")
        summary = _task_summary(record, store)
        steps = [_task_step(step) for step in store.list_turn_steps(trace_id)]
        return TaskRunDetailResponse(
            **summary.model_dump(),
            user_content=record.user_content,
            checkpoint=dict(record.checkpoint),
            steps=steps,
        )

    @application.post(
        "/v1/sessions/{session_id}/interrupt",
        tags=["tasks"],
        dependencies=[Depends(verify_api_key)],
    )
    async def interrupt_session(session_id: str, request: Request) -> dict[str, Any]:
        loop = getattr(request.app.state.runtime, "agent_loop", None)
        if loop is None:
            raise HTTPException(status_code=503, detail="Agent loop is unavailable")
        result = loop.request_interrupt(f"api:{session_id}", sender="dashboard", command="/stop")
        return {"status": result.status, "message": result.message, "session_id": session_id}

    @application.post(
        "/v1/tasks/{trace_id}/resume",
        response_model=ChatResponse,
        tags=["tasks"],
        dependencies=[Depends(verify_api_key)],
    )
    async def resume_task(
        trace_id: str,
        request: Request,
        session_id: str = Query(min_length=1, max_length=128),
        timeout_seconds: float = Query(default=120.0, ge=1.0, le=300.0),
        mode: str = Query(default="balanced", pattern="^(fast|balanced|deep)$"),
    ) -> ChatResponse:
        runtime = request.app.state.runtime
        store = _reliability_store(runtime)
        record = store.get_task_run(trace_id) if store is not None else None
        if record is None or record.session_key != f"api:{session_id}":
            raise HTTPException(status_code=404, detail="Task trace not found")
        if record.status not in {TASK_CANCELLED, TASK_FAILED, TASK_INTERRUPTED, TASK_NEEDS_REVIEW}:
            raise HTTPException(status_code=409, detail="当前任务状态不支持重试")
        started = time.perf_counter()
        try:
            request_id, outbound = await runtime.api_channel.request(
                session_id=session_id,
                sender_id="dashboard",
                content=record.user_content,
                timeout=timeout_seconds,
                mode=mode,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise HTTPException(status_code=504, detail="Agent response timeout") from exc
        return _chat_response(runtime=runtime, request_id=request_id, session_id=session_id, outbound=outbound, started=started)

    @application.post(
        "/v1/tasks/{trace_id}/continue",
        response_model=ChatResponse,
        tags=["tasks"],
        dependencies=[Depends(verify_api_key)],
    )
    async def continue_task(
        trace_id: str,
        request: Request,
        session_id: str = Query(min_length=1, max_length=128),
        timeout_seconds: float = Query(default=120.0, ge=1.0, le=300.0),
        mode: str = Query(default="balanced", pattern="^(fast|balanced|deep)$"),
    ) -> ChatResponse:
        """Continue an interrupted task from its last committed step."""
        runtime = request.app.state.runtime
        store = _reliability_store(runtime)
        record = store.get_task_run(trace_id) if store is not None else None
        if record is None or record.session_key != f"api:{session_id}":
            raise HTTPException(status_code=404, detail="Task trace not found")
        if record.status not in {
            TASK_CANCELLED,
            TASK_FAILED,
            TASK_INTERRUPTED,
            TASK_NEEDS_REVIEW,
        }:
            raise HTTPException(status_code=409, detail="当前任务状态不支持继续")
        plan = build_resume_plan(store.list_turn_steps(trace_id))
        if not plan.resumable:
            raise HTTPException(status_code=409, detail=plan.reason)
        request_resume = getattr(runtime.api_channel, "request_resume", None)
        if request_resume is None:
            raise HTTPException(
                status_code=503, detail="Resume channel is unavailable"
            )
        started = time.perf_counter()
        try:
            request_id, outbound = await request_resume(
                session_id=session_id,
                resume_trace_id=trace_id,
                content=record.user_content,
                sender_id="dashboard",
                timeout=timeout_seconds,
                mode=mode,
            )
        except ResumeBlockedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise HTTPException(status_code=504, detail="Agent response timeout") from exc
        return _chat_response(
            runtime=runtime,
            request_id=request_id,
            session_id=session_id,
            outbound=outbound,
            started=started,
        )

    @application.post(
        "/v1/sessions",
        response_model=SessionCreateResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def create_session(
        request: Request,
        project_id: str | None = Query(default=None, max_length=64),
    ) -> SessionCreateResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )

        clean_pid = (project_id or "").strip()
        if clean_pid:
            workspace = Path(request.app.state.runtime.workspace)
            if get_project_record(workspace, clean_pid) is None:
                raise HTTPException(status_code=404, detail="项目工作区不存在")

        # An empty session in the same project bucket is already usable.
        existing_empty = next(
            (
                item
                for item in _dashboard_sessions(manager)
                if int(item.get("message_count", 0) or 0) == 0
                and str(item.get("project_id") or "") == clean_pid
            ),
            None,
        )
        if existing_empty is not None:
            return SessionCreateResponse(session=SessionSummary(**existing_empty))

        meta: dict[str, Any] = {"source": "dashboard"}
        if clean_pid:
            meta["project_id"] = clean_pid

        for _ in range(5):
            session_id = f"web-{uuid.uuid4()}"
            try:
                session = manager.create_session(
                    f"api:{session_id}",
                    metadata=meta,
                )
            except ValueError:
                continue
            return SessionCreateResponse(
                session=SessionSummary(
                    session_id=session_id,
                    title="新会话",
                    preview="",
                    created_at=session.created_at.isoformat(),
                    updated_at=session.updated_at.isoformat(),
                    message_count=0,
                    project_id=clean_pid,
                )
            )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to allocate a unique session id",
        )

    @application.delete(
        "/v1/sessions/{session_id}",
        response_model=SessionDeleteResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_session(session_id: str, request: Request) -> SessionDeleteResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )

        session_key = f"api:{session_id}"
        if not manager.session_exists(session_key):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
        manager.delete_session(session_key)

        # Keep exactly one usable blank session available after deletion.
        sessions = _dashboard_sessions(manager)
        replacement = next(
            (item for item in sessions if int(item.get("message_count", 0) or 0) == 0),
            None,
        )
        if replacement is None:
            replacement_id = f"web-{uuid.uuid4()}"
            created = manager.create_session(
                f"api:{replacement_id}",
                metadata={"source": "dashboard"},
            )
            replacement = {
                "session_id": replacement_id,
                "title": "新会话",
                "preview": "",
                "created_at": created.created_at.isoformat(),
                "updated_at": created.updated_at.isoformat(),
                "message_count": 0,
            }

        return SessionDeleteResponse(
            deleted_session_id=session_id,
            replacement_session=SessionSummary(**replacement),
        )

    @application.patch(
        "/v1/sessions/{session_id}",
        response_model=SessionSummary,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def update_session(
        session_id: str,
        payload: SessionUpdateRequest,
        request: Request,
    ) -> SessionSummary:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None or not hasattr(manager, "update_session_metadata"):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        session_key = f"api:{session_id}"
        if not manager.session_exists(session_key):
            raise HTTPException(status_code=404, detail="Session not found")
        manager.update_session_metadata(
            session_key,
            title=payload.title,
            pinned=payload.pinned,
            project_id=payload.project_id,
        )
        matched = next(
            (
                item
                for item in _dashboard_sessions(manager)
                if item.get("session_id") == session_id
            ),
            None,
        )
        if matched is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return SessionSummary(**matched)

    @application.post(
        "/v1/sessions/{session_id}/truncate",
        response_model=SessionTruncateResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def truncate_session(
        session_id: str,
        payload: SessionTruncateRequest,
        request: Request,
    ) -> SessionTruncateResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None or not hasattr(manager, "truncate_from_seq"):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        session_key = f"api:{session_id}"
        if not manager.session_exists(session_key):
            raise HTTPException(status_code=404, detail="Session not found")
        deleted = manager.truncate_from_seq(session_key, payload.from_seq)
        return SessionTruncateResponse(
            session_id=session_id,
            deleted_count=deleted,
        )

    @application.post(
        "/v1/sessions/{session_id}/fork",
        response_model=SessionForkResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def fork_session_endpoint(
        session_id: str,
        payload: SessionForkRequest,
        request: Request,
    ) -> SessionForkResponse:
        """Fork an existing session up to a given message seq into a new branch session."""
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None or not hasattr(manager, "fork_session"):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        source_key = f"api:{session_id}"
        if not manager.session_exists(source_key):
            raise HTTPException(status_code=404, detail="Session not found")

        new_session_id = f"session-{uuid.uuid4().hex[:12]}"
        new_key = f"api:{new_session_id}"
        forked = manager.fork_session(
            source_key,
            new_key,
            up_to_seq=payload.up_to_seq,
            title=payload.title,
        )
        matched = next(
            (
                item
                for item in _dashboard_sessions(manager)
                if item.get("session_id") == new_session_id
            ),
            None,
        )
        summary = (
            SessionSummary(**matched)
            if matched is not None
            else SessionSummary(
                session_id=new_session_id,
                title=str((forked.metadata or {}).get("title", "分支会话")),
                message_count=len(forked.messages),
            )
        )
        return SessionForkResponse(
            session=summary,
            copied_messages=len(forked.messages),
        )

    @application.get(
        "/v1/sessions/{session_id}/export",
        response_model=SessionExportBundle,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def export_session_endpoint(
        session_id: str,
        request: Request,
    ) -> SessionExportBundle:
        """Export a session as a portable JSON bundle."""
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        key = f"api:{session_id}"
        session = manager.get_existing(key) if hasattr(manager, "get_existing") else None
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        exported_msgs: list[SessionExportMessage] = []
        for msg in session.messages:
            role = str(msg.get("role", ""))
            if role not in {"user", "assistant"}:
                continue
            content = msg.get("content")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content_str = "\n".join(p for p in text_parts if p)
            else:
                content_str = str(content or "")
            raw_trace = msg.get("tool_trace")
            trace_list = raw_trace if isinstance(raw_trace, list) else []
            exported_msgs.append(
                SessionExportMessage(
                    role=role,
                    content=content_str,
                    reasoning=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                    timestamp=str(msg.get("timestamp") or ""),
                    tool_trace=[item for item in trace_list if isinstance(item, dict)],
                )
            )

        from datetime import datetime, timezone

        title = str((session.metadata or {}).get("title") or "新会话")
        return SessionExportBundle(
            version=1,
            session_id=session_id,
            title=title,
            exported_at=datetime.now(timezone.utc).isoformat(),
            messages=exported_msgs,
        )

    @application.post(
        "/v1/sessions/import",
        response_model=SessionImportResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def import_session_endpoint(
        payload: SessionImportRequest,
        request: Request,
    ) -> SessionImportResponse:
        """Import a previously exported JSON bundle into a new session."""
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        new_session_id = f"session-{uuid.uuid4().hex[:12]}"
        new_key = f"api:{new_session_id}"
        session = manager.get_or_create(new_key)
        clean_title = (payload.title or "").strip() or "导入的会话"
        session.metadata["title"] = clean_title
        session.metadata["imported"] = True
        for item in payload.messages:
            extra: dict[str, Any] = {}
            if item.reasoning:
                extra["reasoning_content"] = item.reasoning
            if item.tool_trace:
                extra["tool_trace"] = item.tool_trace
            session.add_message(item.role, item.content, **extra)
        manager.save(session)

        matched = next(
            (
                item
                for item in _dashboard_sessions(manager)
                if item.get("session_id") == new_session_id
            ),
            None,
        )
        summary = (
            SessionSummary(**matched)
            if matched is not None
            else SessionSummary(
                session_id=new_session_id,
                title=clean_title,
                created_at="",
                updated_at="",
                message_count=len(payload.messages),
            )
        )
        return SessionImportResponse(
            session=summary,
            imported_messages=len(payload.messages),
        )

    @application.get(
        "/v1/sessions/{session_id}/stats",
        response_model=SessionStatsResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def session_stats_endpoint(
        session_id: str,
        request: Request,
    ) -> SessionStatsResponse:
        """Compute message, token estimate, and per-tool latency statistics for a session."""
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session store is unavailable",
            )
        key = f"api:{session_id}"
        session = manager.get_existing(key) if hasattr(manager, "get_existing") else None
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        user_messages = 0
        assistant_messages = 0
        total_chars = 0
        tool_buckets: dict[str, dict[str, Any]] = {}

        for msg in session.messages:
            role = str(msg.get("role", ""))
            if role == "user":
                user_messages += 1
            elif role == "assistant":
                assistant_messages += 1
            else:
                continue

            content = msg.get("content")
            if isinstance(content, list):
                text_str = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            else:
                text_str = str(content or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            total_chars += len(text_str) + len(reasoning)

            raw_trace = msg.get("tool_trace")
            if isinstance(raw_trace, list):
                for item in raw_trace:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "unknown")
                    bucket = tool_buckets.setdefault(
                        name,
                        {"calls": 0, "succeeded": 0, "failed": 0, "duration_sum": 0.0},
                    )
                    bucket["calls"] += 1
                    st = str(item.get("status") or "succeeded").lower()
                    if st in {"failed", "timeout", "error", "cancelled"}:
                        bucket["failed"] += 1
                    else:
                        bucket["succeeded"] += 1
                    try:
                        bucket["duration_sum"] += float(item.get("duration_ms") or 0.0)
                    except (TypeError, ValueError):
                        pass

        tools_list = [
            ToolUsageStat(
                name=name,
                calls=b["calls"],
                succeeded=b["succeeded"],
                failed=b["failed"],
                avg_duration_ms=round(b["duration_sum"] / b["calls"], 1) if b["calls"] else 0.0,
            )
            for name, b in sorted(tool_buckets.items(), key=lambda kv: (-kv[1]["calls"], kv[0]))
        ]
        total_tool_calls = sum(t.calls for t in tools_list)
        total_succeeded = sum(t.succeeded for t in tools_list)
        success_rate = round((total_succeeded / total_tool_calls) * 100.0, 1) if total_tool_calls else 100.0
        estimated_tokens = max(1, round(total_chars / 2.2)) if total_chars > 0 else 0

        meta = session.metadata or {}
        forked_raw = str(meta.get("forked_from") or "")
        forked_from = forked_raw.removeprefix("api:") if forked_raw else ""

        return SessionStatsResponse(
            session_id=session_id,
            title=str(meta.get("title") or "新会话"),
            pinned=bool(meta.get("pinned", False)),
            forked_from=forked_from,
            total_messages=user_messages + assistant_messages,
            user_messages=user_messages,
            assistant_messages=assistant_messages,
            total_chars=total_chars,
            estimated_tokens=estimated_tokens,
            total_tool_calls=total_tool_calls,
            tool_success_rate=success_rate,
            tools=tools_list,
            created_at=session.created_at.isoformat() if getattr(session, "created_at", None) else "",
            updated_at=session.updated_at.isoformat() if getattr(session, "updated_at", None) else "",
        )

    @application.post(
        "/v1/chat/stream",
        tags=["chat"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        """Stream observable Agent events and model answer deltas as NDJSON."""

        runtime = request.app.state.runtime
        if not runtime.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent runtime is not ready",
            )

        effective_mode, should_block, today_cost, budget_limit = evaluate_daily_budget(
            _reliability_store(runtime),
            requested_mode=payload.mode,
        )
        if should_block:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"今日模型费用已达预算上限（${today_cost:.4f} / ${budget_limit:.4f}）。",
            )

        started = time.perf_counter()

        heartbeat_seconds = max(
            0.02,
            parse_float_env("AGENT_STREAM_HEARTBEAT_SECONDS", 15.0),
        )

        async def generate():
            stream_iter = None
            next_task: asyncio.Task[Any] | None = None
            try:
                stream_kwargs: dict[str, Any] = {
                    "session_id": payload.session_id,
                    "sender_id": payload.sender_id,
                    "content": payload.message,
                    "timeout": payload.timeout_seconds,
                }
                if effective_mode != "balanced":
                    stream_kwargs["mode"] = effective_mode
                if payload.media:
                    stream_kwargs["media"] = list(payload.media)

                stream_iter = runtime.api_channel.request_stream(**stream_kwargs).__aiter__()
                while True:
                    if next_task is None:
                        next_task = asyncio.create_task(stream_iter.__anext__())
                    done, _ = await asyncio.wait({next_task}, timeout=heartbeat_seconds)
                    if not done:
                        if await request.is_disconnected():
                            loop = getattr(runtime, "agent_loop", None)
                            if loop is not None:
                                loop.request_interrupt(
                                    f"api:{payload.session_id}",
                                    sender="client_disconnect",
                                    command="/disconnect",
                                )
                            return
                        yield json.dumps(
                            {
                                "type": "ping",
                                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                            },
                            ensure_ascii=False,
                        ) + "\n"
                        continue

                    try:
                        request_id, event = next_task.result()
                    except StopAsyncIteration:
                        next_task = None
                        break
                    finally:
                        next_task = None

                    if await request.is_disconnected():
                        loop = getattr(runtime, "agent_loop", None)
                        if loop is not None:
                            loop.request_interrupt(
                                f"api:{payload.session_id}",
                                sender="client_disconnect",
                                command="/disconnect",
                            )
                        return
                    if event.get("type") == "turn_finished":
                        response = _chat_response(
                            runtime=runtime,
                            request_id=request_id,
                            session_id=payload.session_id,
                            outbound=event["outbound"],
                            started=started,
                        )
                        wire_event = {
                            "type": "turn_finished",
                            "response": response.model_dump(),
                        }
                    else:
                        wire_event = event
                    yield json.dumps(wire_event, ensure_ascii=False) + "\n"
            except asyncio.CancelledError:
                loop = getattr(runtime, "agent_loop", None)
                if loop is not None:
                    loop.request_interrupt(
                        f"api:{payload.session_id}",
                        sender="client_disconnect",
                        command="/disconnect",
                    )
                raise
            except (TimeoutError, asyncio.TimeoutError):
                yield json.dumps(
                    {"type": "error", "message": "Agent response timeout"},
                    ensure_ascii=False,
                ) + "\n"
            finally:
                if next_task is not None and not next_task.done():
                    next_task.cancel()
                    await asyncio.gather(next_task, return_exceptions=True)
                if stream_iter is not None and hasattr(stream_iter, "aclose"):
                    try:
                        await stream_iter.aclose()
                    except Exception:
                        pass

        return StreamingResponse(
            generate(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    async def decide_operation(
        operation_id: str,
        payload: OperationDecisionRequest,
        request: Request,
        *,
        decision: str,
    ) -> ChatResponse:
        runtime = request.app.state.runtime
        store = _reliability_store(runtime)
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Operation journal is unavailable",
            )
        operation = store.get_operation(operation_id)
        expected_session = f"api:{payload.session_id}"
        if operation is None or operation.session_key != expected_session:
            raise HTTPException(status_code=404, detail="Operation not found")
        if operation.status != PENDING_CONFIRMATION:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Operation is already {operation.status}",
            )
        pending = store.get_pending_operation(expected_session)
        if pending is None or pending.operation_id != operation_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Operation is no longer the active confirmation",
            )

        started = time.perf_counter()
        if operation.tool_name == "delete_file":
            content = "确认删除" if decision == "confirm" else "取消删除"
        else:
            content = "确认执行" if decision == "confirm" else "取消操作"
        try:
            request_id, outbound = await runtime.api_channel.request(
                session_id=payload.session_id,
                sender_id="dashboard",
                content=content,
                timeout=payload.timeout_seconds,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Agent response timeout",
            ) from exc
        return _chat_response(
            runtime=runtime,
            request_id=request_id,
            session_id=payload.session_id,
            outbound=outbound,
            started=started,
        )

    @application.post(
        "/v1/operations/{operation_id}/confirm",
        response_model=ChatResponse,
        tags=["operations"],
        dependencies=[Depends(verify_api_key)],
    )
    async def confirm_operation(
        operation_id: str,
        payload: OperationDecisionRequest,
        request: Request,
    ) -> ChatResponse:
        return await decide_operation(
            operation_id, payload, request, decision="confirm"
        )

    @application.post(
        "/v1/operations/{operation_id}/cancel",
        response_model=ChatResponse,
        tags=["operations"],
        dependencies=[Depends(verify_api_key)],
    )
    async def cancel_operation(
        operation_id: str,
        payload: OperationDecisionRequest,
        request: Request,
    ) -> ChatResponse:
        return await decide_operation(
            operation_id, payload, request, decision="cancel"
        )

    @application.post(
        "/v1/operations/{operation_id}/decide",
        response_model=ChatResponse,
        tags=["operations"],
        dependencies=[Depends(verify_api_key)],
    )
    async def decide_operation_endpoint(
        operation_id: str,
        payload: OperationDecideRequest,
        request: Request,
    ) -> ChatResponse:
        return await decide_operation(
            operation_id, payload, request, decision=payload.decision
        )

    @application.get(
        "/v1/sessions/{session_id}/messages",
        response_model=SessionHistoryResponse,
        tags=["chat"],
        dependencies=[Depends(verify_api_key)],
    )
    async def session_messages(
        session_id: str,
        request: Request,
    ) -> SessionHistoryResponse:
        manager = getattr(request.app.state.runtime, "session_manager", None)
        if manager is None:
            return SessionHistoryResponse(
                session_id=session_id,
                pending_confirmation=_pending_for_session(
                    request.app.state.runtime, session_id
                ),
            )
        session = manager.get_existing(f"api:{session_id}")
        if session is None:
            return SessionHistoryResponse(
                session_id=session_id,
                pending_confirmation=_pending_for_session(
                    request.app.state.runtime, session_id
                ),
            )
        workspace = getattr(request.app.state.runtime, "workspace", None)
        workspace_path = Path(workspace) if workspace is not None else None
        messages = []
        for idx, item in enumerate(session.messages):
            role = str(item.get("role", ""))
            if role not in {"user", "assistant"}:
                continue
            raw_media = item.get("media") or []
            media_items = [
                _attachment_from_path(workspace_path, str(path))
                for path in raw_media
                if path
            ]
            messages.append(
                SessionMessage(
                    seq=int(item.get("seq", idx) or 0),
                    role=role,
                    content=str(item.get("content", "")),
                    reasoning_content=str(item.get("reasoning_content", "") or ""),
                    timestamp=str(item.get("timestamp", "")),
                    media=media_items,
                    trace=_flatten_trace(
                        {"tool_chain": item.get("tool_chain", [])}
                    ),
                )
            )
        return SessionHistoryResponse(
            session_id=session_id,
            messages=messages,
            pending_confirmation=_pending_for_session(
                request.app.state.runtime, session_id
            ),
        )

    frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    assets_dir = frontend_dist / "assets"
    if assets_dir.is_dir():
        application.mount(
            "/assets", StaticFiles(directory=assets_dir), name="dashboard-assets"
        )

    @application.get("/", include_in_schema=False)
    async def dashboard() -> Any:
        index_file = frontend_dist / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return {
            "service": "TraceMind API",
            "dashboard": "Run the frontend dev server or build frontend/dist",
            "docs": "/docs",
        }

    @application.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Any:
        if full_path.startswith(("v1/", "health", "ready", "docs", "openapi.json", "redoc")):
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path:
            candidate = (frontend_dist / full_path).resolve()
            if (
                candidate.is_file()
                and candidate.is_relative_to(frontend_dist.resolve())
            ):
                return FileResponse(candidate)
        index_file = frontend_dist / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Not Found")

    return application


app = create_app()
