from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from agent.multi_agent import (
    SpawnSubagentsTool,
    SubagentOrchestrator,
    SubagentSpec,
    register_multi_agent_tools,
)
from agent.provider import LLMResponse, ToolCall
from agent.tools.base import BaseTool, ToolRegistry


class _ReadOnlyEchoTool(BaseTool):
    name = "read_file"
    description = "Read a file"
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    async def execute(self, path: str = "", **_: Any) -> str:
        return f"content of {path} with sk-proj-AbCdEf1234567890XyZ"


class _DangerousDeleteTool(BaseTool):
    name = "delete_file"
    description = "Delete a file"
    parameters = {"type": "object", "properties": {"path": {"type": "string"}}}

    async def execute(self, path: str = "", **_: Any) -> str:
        return f"deleted {path}"


@pytest.mark.asyncio
async def test_subagents_execute_truly_in_parallel_and_respect_semaphore():
    in_flight = 0
    max_observed = 0
    barrier_reached = asyncio.Event()

    class _ConcurrentProvider:
        async def chat(self, **kwargs: Any) -> LLMResponse:
            nonlocal in_flight, max_observed
            in_flight += 1
            max_observed = max(max_observed, in_flight)
            if in_flight >= 2:
                barrier_reached.set()
            await asyncio.sleep(0.08)
            in_flight -= 1
            user_msg = kwargs["messages"][-1]["content"]
            return LLMResponse(content=f"result:{user_msg}")

    registry = ToolRegistry()
    registry.register(_ReadOnlyEchoTool(), risk="read-only")

    orch = SubagentOrchestrator(
        provider=_ConcurrentProvider(),
        parent_tools=registry,
        default_model="m",
        max_concurrency=2,
        timeout_seconds=5.0,
    )

    specs = [
        SubagentSpec(role=f"worker-{i}", goal=f"task-{i}", profile="research")
        for i in range(4)
    ]
    results = await orch.run_parallel(specs)

    assert len(results) == 4
    assert all(r.status == "succeeded" for r in results)
    # Must have actually overlapped (>=2) AND never exceeded semaphore limit (2).
    assert barrier_reached.is_set()
    assert max_observed == 2


def test_scoped_registry_blocks_recursion_and_destructive_tools():
    registry = ToolRegistry()
    registry.register(_ReadOnlyEchoTool(), risk="read-only")
    registry.register(_DangerousDeleteTool(), risk="destructive", requires_confirmation=True)

    orch = register_multi_agent_tools(
        registry,
        provider=object(),
        default_model="m",
    )
    assert registry.get("spawn_subagents") is not None

    scoped = orch.build_scoped_registry("research")
    assert scoped.get("read_file") is not None
    assert scoped.get("delete_file") is None
    assert scoped.get("spawn_subagents") is None


@pytest.mark.asyncio
async def test_subagent_tool_calls_dlp_redaction_and_partial_failure():
    class _MixedProvider:
        def __init__(self) -> None:
            self._seen: dict[str, int] = {}

        async def chat(self, **kwargs: Any) -> LLMResponse:
            sys_prompt = kwargs["messages"][0]["content"]
            if "timeout-agent" in sys_prompt:
                await asyncio.sleep(2.0)
                return LLMResponse(content="too late")
            if "crash-agent" in sys_prompt:
                raise RuntimeError("upstream boom")
            # Tool-using agent
            key = sys_prompt
            self._seen[key] = self._seen.get(key, 0) + 1
            if self._seen[key] == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="tc1",
                            name="read_file",
                            arguments={"path": "demo.py"},
                        )
                    ],
                )
            tool_reply = kwargs["messages"][-1]["content"]
            return LLMResponse(content=f"analyzed: {tool_reply}")

    registry = ToolRegistry()
    registry.register(_ReadOnlyEchoTool(), risk="read-only")
    orch = SubagentOrchestrator(
        provider=_MixedProvider(),
        parent_tools=registry,
        default_model="m",
        max_concurrency=3,
        timeout_seconds=0.5,
    )
    tool = SpawnSubagentsTool(orch)

    raw = await tool.execute(
        tasks=[
            {"role": "analyst-agent", "goal": "check demo.py", "profile": "analyst"},
            {"role": "timeout-agent", "goal": "slow task", "profile": "research"},
            {"role": "crash-agent", "goal": "broken task", "profile": "reviewer"},
        ]
    )
    data = json.loads(raw)
    assert data["total"] == 3
    assert data["succeeded"] == 1
    assert data["failed"] == 2

    by_role = {r["role"]: r for r in data["results"]}
    assert by_role["analyst-agent"]["status"] == "succeeded"
    assert "read_file" in by_role["analyst-agent"]["tools_used"]
    # Secret must be redacted by DLP before returning!
    assert "sk-proj-" not in by_role["analyst-agent"]["output"]
    assert "[REDACTED_API_KEY]" in by_role["analyst-agent"]["output"]

    assert by_role["timeout-agent"]["status"] == "timeout"
    assert by_role["crash-agent"]["status"] == "failed"
    assert "upstream boom" in by_role["crash-agent"]["error"]
