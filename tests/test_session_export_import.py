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


def test_session_export_and_import_roundtrip(tmp_path: Path):
    runtime = _make_runtime(tmp_path)
    sm: SessionManager = runtime.session_manager
    try:
        session = sm.get_or_create("api:src-001")
        session.metadata["title"] = "架构评审记录"
        session.add_message("user", "请总结熔断器状态机")
        session.add_message(
            "assistant",
            "熔断器包含 CLOSED、OPEN、HALF_OPEN 三态。",
            reasoning_content="先回顾 ResilientLLMProvider 实现",
        )
        sm.save(session)

        with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
            # Export
            exp = client.get("/v1/sessions/src-001/export")
            assert exp.status_code == 200
            bundle = exp.json()
            assert bundle["version"] == 1
            assert bundle["session_id"] == "src-001"
            assert bundle["title"] == "架构评审记录"
            assert len(bundle["messages"]) == 2
            assert bundle["messages"][0]["role"] == "user"
            assert bundle["messages"][1]["reasoning"] == "先回顾 ResilientLLMProvider 实现"

            # Import into a fresh session
            imp = client.post(
                "/v1/sessions/import",
                json={
                    "title": f"{bundle['title']} (备份恢复)",
                    "messages": bundle["messages"],
                },
            )
            assert imp.status_code == 200
            imp_data = imp.json()
            assert imp_data["imported_messages"] == 2
            new_id = imp_data["session"]["session_id"]
            assert new_id != "src-001"
            assert imp_data["session"]["title"] == "架构评审记录 (备份恢复)"

            # Verify imported messages exist via history endpoint
            hist = client.get(f"/v1/sessions/{new_id}/messages")
            assert hist.status_code == 200
            msgs = hist.json()["messages"]
            assert len(msgs) == 2
            assert msgs[0]["content"] == "请总结熔断器状态机"
            assert "HALF_OPEN" in msgs[1]["content"]
    finally:
        sm.close()


def test_session_export_missing_and_import_validation(tmp_path: Path):
    runtime = _make_runtime(tmp_path)
    try:
        with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
            assert client.get("/v1/sessions/does-not-exist/export").status_code == 404
            assert client.post("/v1/sessions/import", json={"title": "empty", "messages": []}).status_code == 422
    finally:
        runtime.session_manager.close()
