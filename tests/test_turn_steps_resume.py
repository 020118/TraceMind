from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.bus.queue import MessageBus
from agent.bus.events import InboundMessage
from agent.looping.core import AgentLoop
from agent.looping.ports import AgentLoopConfig, AgentLoopDeps, LLMConfig, MemoryConfig
from agent.looping.resume import (
    ACTION_CALL_MODEL,
    ACTION_EXECUTE_TOOLS,
    ACTION_NEEDS_REVIEW,
    build_resume_plan,
)
from agent.provider import LLMResponse
from agent.reliability import ReliabilityStore
from agent.reliability.journal import (
    STEP_CONTEXT,
    STEP_FINAL,
    STEP_MODEL,
    STEP_PENDING,
    STEP_RUNNING,
    STEP_SUCCEEDED,
    STEP_TOOL,
    STEP_UNKNOWN,
    STEP_USER,
    TASK_INTERRUPTED,
    TASK_SUCCEEDED,
)
from agent.tools.base import BaseTool, ToolRegistry
from session.manager import SessionManager


class _CountingTool(BaseTool):
    name = "echo"
    description = "echo text"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def execute(self, text: str = "") -> str:
        self.calls.append(text)
        return f"echo:{text}"


class _FinalProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def chat(self, **kwargs) -> LLMResponse:
        self.calls.append(kwargs)
        return LLMResponse(content="resumed answer")


def _append_context(store: ReliabilityStore, trace_id: str) -> None:
    store.append_turn_step(
        trace_id,
        kind=STEP_USER,
        status=STEP_SUCCEEDED,
        payload={"content": "do the thing"},
    )
    store.append_turn_step(
        trace_id,
        kind=STEP_CONTEXT,
        status=STEP_SUCCEEDED,
        payload={
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "do the thing"},
            ]
        },
    )


def _append_model_with_two_calls(store: ReliabilityStore, trace_id: str) -> None:
    store.append_turn_step(
        trace_id,
        kind=STEP_MODEL,
        status=STEP_SUCCEEDED,
        payload={
            "content": "",
            "tool_calls": [
                {"id": "call-1", "name": "echo", "arguments": {"text": "done"}},
                {"id": "call-2", "name": "echo", "arguments": {"text": "pending"}},
            ],
        },
    )


def test_plan_executes_only_pending_tools(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    _append_context(store, task.trace_id)
    _append_model_with_two_calls(store, task.trace_id)
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_SUCCEEDED,
        call_id="call-1",
        tool_name="echo",
        payload={
            "arguments": {"text": "done"},
            "content": "echo:done",
            "result": "echo:done",
        },
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_PENDING,
        call_id="call-2",
        tool_name="echo",
        payload={"arguments": {"text": "pending"}},
    )

    plan = build_resume_plan(store.list_turn_steps(task.trace_id))

    assert plan.action == ACTION_EXECUTE_TOOLS
    assert [tool.call_id for tool in plan.pending_tools] == ["call-2"]
    assert plan.iteration == 1
    assert plan.tools_used == ["echo"]
    assert any(
        message.get("role") == "tool" and message.get("content") == "echo:done"
        for message in plan.messages
    )
    store.close()


def test_plan_blocks_when_tool_was_running(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    _append_context(store, task.trace_id)
    _append_model_with_two_calls(store, task.trace_id)
    running = store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_RUNNING,
        call_id="call-1",
        tool_name="echo",
        payload={"arguments": {"text": "done"}},
    )

    store.finalize_interrupted_steps(task.trace_id, error="cancelled")
    steps = store.list_turn_steps(task.trace_id)
    assert next(step for step in steps if step.seq == running.seq).status == STEP_UNKNOWN

    plan = build_resume_plan(steps)
    assert plan.action == ACTION_NEEDS_REVIEW
    assert "副作用" in plan.reason
    store.close()


@pytest.mark.asyncio
async def test_resume_executes_pending_tool_and_skips_completed_one(
    tmp_path: Path,
) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    sessions = SessionManager(tmp_path)
    tool = _CountingTool()
    registry = ToolRegistry()
    registry.register(tool)
    provider = _FinalProvider()
    loop = AgentLoop(
        AgentLoopDeps(
            bus=MessageBus(),
            provider=provider,  # type: ignore[arg-type]
            tools=registry,
            session_manager=sessions,
            workspace=tmp_path,
            reliability_store=store,
        ),
        AgentLoopConfig(
            llm=LLMConfig(model="test", max_iterations=3, system_prompt="system"),
            memory=MemoryConfig(window=8),
        ),
    )
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    _append_context(store, task.trace_id)
    _append_model_with_two_calls(store, task.trace_id)
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_SUCCEEDED,
        call_id="call-1",
        tool_name="echo",
        payload={
            "arguments": {"text": "done"},
            "content": "echo:done",
            "result": "echo:done",
        },
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_PENDING,
        call_id="call-2",
        tool_name="echo",
        payload={"arguments": {"text": "pending"}},
    )
    store.update_task_run(
        task.trace_id,
        status=TASK_INTERRUPTED,
        phase="interrupted",
    )

    outbound = await loop._process(
        InboundMessage(
            channel="api",
            sender_id="alice",
            chat_id="req",
            content="do the thing",
            metadata={"_resume_trace_id": task.trace_id, "mode": "balanced"},
            session_key_override="api:alice",
        ),
        dispatch_outbound=False,
    )

    assert outbound.content == "resumed answer"
    # Only the pending call runs; the committed call is replayed from the ledger.
    assert tool.calls == ["pending"]
    record = store.get_task_run(task.trace_id)
    assert record is not None
    assert record.status == TASK_SUCCEEDED
    steps = store.list_turn_steps(task.trace_id)
    assert any(step.kind == STEP_FINAL and step.status == STEP_SUCCEEDED for step in steps)
    step_2 = next(step for step in steps if step.kind == STEP_TOOL and step.call_id == "call-2")
    assert step_2.status == STEP_SUCCEEDED
    session = sessions.get_or_create("api:alice")
    assert any(message.get("role") == "user" for message in session.messages)
    assert any(message.get("role") == "assistant" for message in session.messages)
    sessions.close()
    store.close()


def test_plan_calls_model_after_all_tools_finished(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    _append_context(store, task.trace_id)
    _append_model_with_two_calls(store, task.trace_id)
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_SUCCEEDED,
        call_id="call-1",
        tool_name="echo",
        payload={"arguments": {"text": "done"}, "content": "echo:done"},
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_SUCCEEDED,
        call_id="call-2",
        tool_name="echo",
        payload={"arguments": {"text": "pending"}, "content": "echo:pending"},
    )

    plan = build_resume_plan(store.list_turn_steps(task.trace_id))
    assert plan.action == ACTION_CALL_MODEL
    assert plan.iteration == 1
    assert plan.messages[-1]["role"] == "tool"
    store.close()


@pytest.mark.asyncio
async def test_normal_turn_records_user_context_model_and_final_steps(
    tmp_path: Path,
) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    sessions = SessionManager(tmp_path)
    loop = AgentLoop(
        AgentLoopDeps(
            bus=MessageBus(),
            provider=_FinalProvider(),  # type: ignore[arg-type]
            tools=ToolRegistry(),
            session_manager=sessions,
            workspace=tmp_path,
            reliability_store=store,
        ),
        AgentLoopConfig(
            llm=LLMConfig(model="test", max_iterations=2, system_prompt="system"),
            memory=MemoryConfig(window=8),
        ),
    )
    outbound = await loop._process(
        InboundMessage(
            channel="api",
            sender_id="alice",
            chat_id="req",
            content="hello",
            session_key_override="api:alice",
        ),
        dispatch_outbound=False,
    )
    trace_id = str(outbound.metadata.get("trace_id", ""))
    kinds = [step.kind for step in store.list_turn_steps(trace_id)]
    assert kinds[:4] == [STEP_USER, STEP_CONTEXT, STEP_MODEL, STEP_FINAL]
    assert store.get_task_run(trace_id).status == TASK_SUCCEEDED  # type: ignore[union-attr]
    sessions.close()
    store.close()


class _BlockingProvider:
    async def chat(self, **_kwargs) -> LLMResponse:
        await asyncio.Event().wait()
        return LLMResponse(content="never")


@pytest.mark.asyncio
async def test_interrupt_marks_running_model_step_unknown(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    sessions = SessionManager(tmp_path)
    bus = MessageBus()
    loop = AgentLoop(
        AgentLoopDeps(
            bus=bus,
            provider=_BlockingProvider(),  # type: ignore[arg-type]
            tools=ToolRegistry(),
            session_manager=sessions,
            workspace=tmp_path,
            reliability_store=store,
        ),
        AgentLoopConfig(
            llm=LLMConfig(model="test", max_iterations=2, system_prompt="system"),
            memory=MemoryConfig(window=8),
        ),
    )
    run_task = asyncio.create_task(loop.run())
    await bus.publish_inbound(
        InboundMessage(
            channel="api",
            sender_id="alice",
            chat_id="req",
            content="hello",
            session_key_override="api:alice",
        )
    )
    trace_id = ""
    for _ in range(200):
        await asyncio.sleep(0.01)
        tasks = store.list_task_runs(session_key="api:alice")
        if not tasks:
            continue
        trace_id = tasks[0].trace_id
        if any(
            step.kind == STEP_MODEL and step.status == STEP_RUNNING
            for step in store.list_turn_steps(trace_id)
        ):
            break
    assert trace_id

    result = loop.request_interrupt("api:alice")
    await asyncio.sleep(0.1)
    assert result.status == "interrupted"
    steps = store.list_turn_steps(trace_id)
    model_step = next(step for step in steps if step.kind == STEP_MODEL)
    assert model_step.status == STEP_UNKNOWN
    record = store.get_task_run(trace_id)
    assert record is not None and record.status == TASK_INTERRUPTED

    loop.stop()
    run_task.cancel()
    try:
        await run_task
    except asyncio.CancelledError:
        pass
    sessions.close()
    store.close()
