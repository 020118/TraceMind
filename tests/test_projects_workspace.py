from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent.bus.queue import MessageBus
from agent.looping.core import AgentLoop
from agent.looping.ports import AgentLoopConfig, AgentLoopDeps, LLMConfig
from agent.provider import LLMResponse
from agent.tools.base import ToolRegistry
from api.app import create_app
from api.projects import create_project, write_project_memory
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


def test_project_workspace_crud_collapse_and_multi_session(tmp_path: Path):
    existing_dir = tmp_path / "existing_repo"
    existing_dir.mkdir()
    runtime = _make_runtime(tmp_path)
    sm: SessionManager = runtime.session_manager
    try:
        with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
            # 1. Create project pointing to an existing folder
            r1 = client.post(
                "/v1/projects",
                json={
                    "name": "TraceMind 主仓",
                    "root_path": str(existing_dir),
                    "description": "核心代码库",
                    "create_if_missing": False,
                    "initial_memory": "- 统一使用 pytest 验证",
                },
            )
            assert r1.status_code == 201
            p1 = r1.json()
            assert p1["name"] == "TraceMind 主仓"
            assert p1["root_path"] == str(existing_dir.resolve())
            assert p1["collapsed"] is False
            assert (existing_dir / ".tracemind" / "MEMORY.md").is_file()

            # 2. Create project with auto-created directory
            r2 = client.post(
                "/v1/projects",
                json={
                    "name": "实验项目",
                    "root_path": "exp-folder",
                    "create_if_missing": True,
                },
            )
            assert r2.status_code == 201
            p2 = r2.json()
            assert Path(p2["root_path"]).is_dir()

            # 3. Collapse and expand project
            patched = client.patch(f"/v1/projects/{p1['id']}", json={"collapsed": True})
            assert patched.status_code == 200
            assert patched.json()["collapsed"] is True

            # 4. Create multiple sessions inside the same project
            s1 = client.post(f"/v1/sessions?project_id={p1['id']}")
            assert s1.status_code == 201
            sid1 = s1.json()["session"]["session_id"]
            assert s1.json()["session"]["project_id"] == p1["id"]

            # Add a message to s1 so s2 creates a distinct second session in the same project
            sess1 = sm.get_existing(f"api:{sid1}")
            assert sess1 is not None
            sess1.add_message("user", "会话 A 的任务")
            sm.save(sess1)

            s2 = client.post(f"/v1/sessions?project_id={p1['id']}")
            assert s2.status_code == 201
            sid2 = s2.json()["session"]["session_id"]
            assert sid2 != sid1
            assert s2.json()["session"]["project_id"] == p1["id"]

            # 5. List projects shows session_count == 2
            listed = client.get("/v1/projects")
            assert listed.status_code == 200
            by_id = {item["id"]: item for item in listed.json()["projects"]}
            assert by_id[p1["id"]]["session_count"] == 2
            assert by_id[p1["id"]]["collapsed"] is True

            # 6. Update & read project shared memory
            mem_put = client.put(
                f"/v1/projects/{p1['id']}/memory",
                json={"content": "# 共享规范\n- API 统一前缀 /v1\n- 严禁提交 .env"},
            )
            assert mem_put.status_code == 200
            assert "API 统一前缀 /v1" in mem_put.json()["content"]

            mem_get = client.get(f"/v1/projects/{p1['id']}/memory")
            assert mem_get.status_code == 200
            assert "严禁提交 .env" in mem_get.json()["content"]

            # 7. Deleting project unbinds sessions safely without deleting them
            deleted = client.delete(f"/v1/projects/{p1['id']}")
            assert deleted.status_code == 200
            assert deleted.json()["unbound_sessions"] == 2
            assert sm.session_exists(f"api:{sid1}")
            assert sm.session_exists(f"api:{sid2}")
    finally:
        sm.close()


@pytest.mark.asyncio
async def test_multi_sessions_in_same_project_share_memory_but_isolate_history(tmp_path: Path):
    proj_dir = tmp_path / "alpha_proj"
    proj_dir.mkdir()
    rec = create_project(
        tmp_path,
        name="Alpha 项目",
        root_path=str(proj_dir),
        description="共享架构记忆测试",
    )
    write_project_memory(
        tmp_path,
        rec.id,
        "# Alpha 共享共识\n- 数据库必须使用 PostgreSQL 16\n- 禁止引入全局可变单例",
    )

    bus = MessageBus()
    sm = SessionManager(tmp_path)
    tools = ToolRegistry()

    # Create two sessions inside Alpha project + one outside
    sm.create_session("api:alpha-s1", metadata={"project_id": rec.id})
    sm.create_session("api:alpha-s2", metadata={"project_id": rec.id})
    sm.create_session("api:other-s3", metadata={})

    captured_prompts: dict[str, str] = {}

    class _RecordingProvider:
        async def chat(self, *, messages, **kwargs) -> LLMResponse:
            joined = "\n".join(str(m.get("content") or "") for m in messages)
            if "会话1专属暗号" in joined:
                captured_prompts["s1"] = joined
                return LLMResponse(content="收到会话1")
            if "会话2提问" in joined:
                captured_prompts["s2"] = joined
                return LLMResponse(content="收到会话2")
            captured_prompts["s3"] = joined
            return LLMResponse(content="收到外部会话")

    loop = AgentLoop(
        AgentLoopDeps(
            bus=bus,
            provider=_RecordingProvider(),
            tools=tools,
            session_manager=sm,
            workspace=tmp_path,
        ),
        AgentLoopConfig(llm=LLMConfig(model="m")),
    )
    try:
        await loop.process_direct("会话1专属暗号：BLUE_TIGER", session_key="api:alpha-s1")
        await loop.process_direct("会话2提问：数据库选型是什么？", session_key="api:alpha-s2")
        await loop.process_direct("外部会话提问", session_key="api:other-s3")

        # Both sessions in Alpha project receive the shared project memory
        assert "PostgreSQL 16" in captured_prompts["s1"]
        assert "PostgreSQL 16" in captured_prompts["s2"]
        # Session 2 does NOT leak Session 1's isolated short-term conversation history
        assert "BLUE_TIGER" not in captured_prompts["s2"]
        # External session does NOT receive Alpha project's shared memory
        assert "PostgreSQL 16" not in captured_prompts["s3"]
    finally:
        loop.close()
        sm.close()
