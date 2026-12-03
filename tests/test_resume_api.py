from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent.bus.events import OutboundMessage
from agent.reliability import ReliabilityStore
from agent.reliability.journal import (
    STEP_CONTEXT,
    STEP_MODEL,
    STEP_PENDING,
    STEP_SUCCEEDED,
    STEP_TOOL,
    STEP_USER,
    TASK_INTERRUPTED,
)
from api.app import create_app


class _ResumeChannel:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.calls: list[dict] = []

    async def request_resume(self, **kwargs):
        self.calls.append(kwargs)
        return (
            "req-resume",
            OutboundMessage(
                channel="api",
                chat_id="req-resume",
                content="continued",
                metadata={"trace_id": self.trace_id, "tools_used": [], "tool_chain": []},
            ),
        )


class _Runtime:
    def __init__(self, store: ReliabilityStore, channel: _ResumeChannel) -> None:
        self.reliability_store = store
        self.api_channel = channel
        self.workspace = None
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


def _build_resumable_task(store: ReliabilityStore) -> str:
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_USER,
        status=STEP_SUCCEEDED,
        payload={"content": "do the thing"},
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_CONTEXT,
        status=STEP_SUCCEEDED,
        payload={"messages": [{"role": "user", "content": "do the thing"}]},
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_MODEL,
        status=STEP_SUCCEEDED,
        payload={
            "content": "",
            "tool_calls": [
                {"id": "call-1", "name": "echo", "arguments": {"text": "hi"}}
            ],
        },
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_PENDING,
        call_id="call-1",
        tool_name="echo",
        payload={"arguments": {"text": "hi"}},
    )
    store.update_task_run(
        task.trace_id, status=TASK_INTERRUPTED, phase="interrupted"
    )
    return task.trace_id


def test_continue_endpoint_submits_resume_request(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    trace_id = _build_resumable_task(store)
    channel = _ResumeChannel(trace_id)
    app = create_app(runtime_factory=lambda: _Runtime(store, channel))

    with TestClient(app) as client:
        response = client.post(
            f"/v1/tasks/{trace_id}/continue",
            params={"session_id": "alice"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "continued"
        assert channel.calls
        assert channel.calls[0]["resume_trace_id"] == trace_id

        listed = client.get("/v1/sessions/alice/tasks")
        assert listed.status_code == 200
        tasks = listed.json()["tasks"]
        assert tasks[0]["resumable"] is True
        assert tasks[0]["user_preview"] == "do the thing"

        detail = client.get(
            f"/v1/tasks/{trace_id}", params={"session_id": "alice"}
        )
        assert detail.status_code == 200
        assert [step["kind"] for step in detail.json()["steps"]][:3] == [
            STEP_USER,
            STEP_CONTEXT,
            STEP_MODEL,
        ]
    store.close()


def test_continue_endpoint_rejects_uncertain_tool(tmp_path: Path) -> None:
    store = ReliabilityStore(tmp_path / "reliability.db")
    task = store.create_task_run(
        session_key="api:alice",
        channel="api",
        chat_id="req",
        user_content="do the thing",
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_CONTEXT,
        status=STEP_SUCCEEDED,
        payload={"messages": [{"role": "user", "content": "do the thing"}]},
    )
    store.append_turn_step(
        task.trace_id,
        kind=STEP_TOOL,
        status=STEP_PENDING,
        call_id="call-1",
        tool_name="echo",
        payload={"arguments": {"text": "hi"}},
    )
    # Simulate a crash mid-tool: PENDING was promoted to RUNNING then finalized.
    steps = store.list_turn_steps(task.trace_id)
    store.update_turn_step(task.trace_id, steps[-1].seq, status="RUNNING")
    store.finalize_interrupted_steps(task.trace_id, error="cancelled")
    store.update_task_run(
        task.trace_id, status=TASK_INTERRUPTED, phase="interrupted"
    )
    channel = _ResumeChannel(task.trace_id)
    app = create_app(runtime_factory=lambda: _Runtime(store, channel))

    with TestClient(app) as client:
        response = client.post(
            f"/v1/tasks/{task.trace_id}/continue",
            params={"session_id": "alice"},
        )
        assert response.status_code == 409
        assert "副作用" in response.json()["detail"]
        assert not channel.calls
    store.close()
