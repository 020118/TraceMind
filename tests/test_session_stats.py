from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.app import create_app
from session.manager import SessionManager


def _make_runtime(workspace: Path):
    sm = SessionManager(workspace)

    async def _noop():
        return None

    return SimpleNamespace(
        workspace=workspace,
        session_manager=sm,
        rag_service=None,
        agent_loop=None,
        provider=None,
        task_journal=None,
        config=None,
        start=_noop,
        stop=_noop,
    )


def test_session_stats_aggregates_messages_and_tools(tmp_path: Path):
    runtime = _make_runtime(tmp_path)
    sm: SessionManager = runtime.session_manager
    try:
        session = sm.get_or_create("api:stats-1")
        session.metadata["title"] = "性能分析会话"
        session.metadata["pinned"] = True
        session.metadata["forked_from"] = "api:root-0"
        session.add_message("user", "请检索知识库并运行代码")
        session.add_message(
            "assistant",
            "已完成检索和沙箱计算。",
            reasoning_content="先查文档再算结果",
            tool_trace=[
                {"name": "knowledge_search", "status": "succeeded", "duration_ms": 120},
                {"name": "knowledge_search", "status": "succeeded", "duration_ms": 180},
                {"name": "run_python_sandbox", "status": "failed", "duration_ms": 50},
            ],
        )
        sm.save(session)

        with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
            resp = client.get("/v1/sessions/stats-1/stats")
            assert resp.status_code == 200
            data = resp.json()
            assert data["session_id"] == "stats-1"
            assert data["title"] == "性能分析会话"
            assert data["pinned"] is True
            assert data["forked_from"] == "root-0"
            assert data["total_messages"] == 2
            assert data["user_messages"] == 1
            assert data["assistant_messages"] == 1
            assert data["total_chars"] > 0
            assert data["estimated_tokens"] > 0
            assert data["total_tool_calls"] == 3
            assert data["tool_success_rate"] == 66.7
            assert data["tools"][0]["name"] == "knowledge_search"
            assert data["tools"][0]["calls"] == 2
            assert data["tools"][0]["avg_duration_ms"] == 150.0
            assert data["tools"][1]["name"] == "run_python_sandbox"
            assert data["tools"][1]["failed"] == 1

            assert client.get("/v1/sessions/missing-id/stats").status_code == 404
    finally:
        sm.close()
