"""Pure resume planning for the passive Agent loop.

The ledger is append-only.  This module turns it back into an OpenAI-style
message list and decides the next safe action.  It never executes tools; that
is the Agent loop's job.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent.reliability.journal import (
    STEP_AWAITING_CONFIRMATION,
    STEP_CONTEXT,
    STEP_FAILED,
    STEP_FINAL,
    STEP_MODEL,
    STEP_PENDING,
    STEP_RUNNING,
    STEP_SUCCEEDED,
    STEP_TOOL,
    STEP_UNKNOWN,
    TurnStepRecord,
)

ACTION_CALL_MODEL = "call_model"
ACTION_EXECUTE_TOOLS = "execute_tools"
ACTION_AWAIT_CONFIRMATION = "await_confirmation"
ACTION_NEEDS_REVIEW = "needs_review"
ACTION_COMPLETED = "completed"

_UNTRUSTED_TOOL_NAMES = frozenset({"web_fetch", "web_search", "knowledge_search"})


class ResumeBlockedError(RuntimeError):
    """Raised when a task cannot be resumed without human review."""


@dataclass(frozen=True, slots=True)
class PendingTool:
    seq: int
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ResumePlan:
    action: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_tools: list[PendingTool] = field(default_factory=list)
    iteration: int = 0
    tools_used: list[str] = field(default_factory=list)
    tool_chain: list[dict[str, Any]] = field(default_factory=list)
    tainted: bool = False
    reason: str = ""
    operation_id: str = ""

    @property
    def resumable(self) -> bool:
        return self.action in {ACTION_CALL_MODEL, ACTION_EXECUTE_TOOLS}


def _assistant_message(step: TurnStepRecord) -> dict[str, Any]:
    payload = step.payload or {}
    tool_calls = payload.get("tool_calls") or []
    rendered_calls = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments") or {}
        rendered_calls.append(
            {
                "id": str(call.get("id", "")),
                "type": "function",
                "function": {
                    "name": str(call.get("name", "")),
                    "arguments": json.dumps(arguments, ensure_ascii=False, default=str),
                },
            }
        )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": payload.get("content") or None,
    }
    if rendered_calls:
        message["tool_calls"] = rendered_calls
    return message


def _tool_message(step: TurnStepRecord) -> dict[str, Any]:
    payload = step.payload or {}
    content = (
        payload.get("content")
        or payload.get("result")
        or step.error
        or "（工具没有返回内容）"
    )
    return {
        "role": "tool",
        "tool_call_id": step.call_id,
        "content": str(content),
    }


def _chain_entry(step: TurnStepRecord) -> dict[str, Any]:
    payload = step.payload or {}
    return {
        "call_id": step.call_id,
        "name": step.tool_name,
        "arguments": dict(payload.get("arguments") or {}),
        "result": str(payload.get("result") or step.error or ""),
        "status": "succeeded" if step.status == STEP_SUCCEEDED else "failed",
        "duration_ms": int(payload.get("duration_ms") or 0),
        "operation_id": step.operation_id,
    }


def build_resume_plan(steps: list[TurnStepRecord]) -> ResumePlan:
    """Rebuild messages and choose the next action from a turn ledger."""
    if not steps:
        return ResumePlan(
            action=ACTION_NEEDS_REVIEW,
            reason="任务没有可恢复的步骤记录",
        )

    context_step = next(
        (
            step
            for step in steps
            if step.kind == STEP_CONTEXT and step.status == STEP_SUCCEEDED
        ),
        None,
    )
    if context_step is None:
        return ResumePlan(
            action=ACTION_NEEDS_REVIEW,
            reason="缺少已提交的 context 步骤，无法重建模型上下文",
        )
    messages = list(context_step.payload.get("messages") or [])

    pending_tools: list[PendingTool] = []
    tools_used: list[str] = []
    tool_chain: list[dict[str, Any]] = []
    tainted = False
    model_count = 0
    needs_review_reason = ""
    await_confirmation_id = ""
    completed = False

    for step in steps:
        if step.kind == STEP_MODEL:
            if step.status == STEP_SUCCEEDED:
                model_count += 1
                messages.append(_assistant_message(step))
            # A RUNNING/UNKNOWN/FAILED model call has no side effect; it is safe
            # to retry the model with the rebuilt messages.
            continue

        if step.kind == STEP_TOOL:
            if step.status == STEP_PENDING:
                pending_tools.append(
                    PendingTool(
                        seq=step.seq,
                        call_id=step.call_id,
                        name=step.tool_name,
                        arguments=dict(step.payload.get("arguments") or {}),
                    )
                )
                continue
            if step.status in {STEP_RUNNING, STEP_UNKNOWN}:
                needs_review_reason = (
                    f"工具 {step.tool_name} 在中断时仍在执行，副作用是否发生未知"
                )
                continue
            if step.status == STEP_AWAITING_CONFIRMATION:
                await_confirmation_id = step.operation_id
                continue
            if step.status in {STEP_SUCCEEDED, STEP_FAILED}:
                tools_used.append(step.tool_name)
                messages.append(_tool_message(step))
                tool_chain.append(_chain_entry(step))
                if (
                    step.tool_name in _UNTRUSTED_TOOL_NAMES
                    or step.tool_name.startswith("mcp_")
                ):
                    tainted = True
                continue

        if step.kind == STEP_FINAL and step.status == STEP_SUCCEEDED:
            completed = True

    if needs_review_reason:
        return ResumePlan(
            action=ACTION_NEEDS_REVIEW,
            messages=messages,
            pending_tools=pending_tools,
            iteration=model_count,
            tools_used=tools_used,
            tool_chain=tool_chain,
            tainted=tainted,
            reason=needs_review_reason,
        )
    if await_confirmation_id:
        return ResumePlan(
            action=ACTION_AWAIT_CONFIRMATION,
            messages=messages,
            iteration=model_count,
            tools_used=tools_used,
            tool_chain=tool_chain,
            tainted=tainted,
            reason="任务正在等待用户确认破坏性操作",
            operation_id=await_confirmation_id,
        )
    if pending_tools:
        return ResumePlan(
            action=ACTION_EXECUTE_TOOLS,
            messages=messages,
            pending_tools=pending_tools,
            iteration=model_count,
            tools_used=tools_used,
            tool_chain=tool_chain,
            tainted=tainted,
            reason=f"需要执行 {len(pending_tools)} 个尚未开始的工具调用",
        )
    if completed:
        return ResumePlan(
            action=ACTION_COMPLETED,
            messages=messages,
            iteration=model_count,
            tools_used=tools_used,
            tool_chain=tool_chain,
            tainted=tainted,
            reason="任务已经完成",
        )
    return ResumePlan(
        action=ACTION_CALL_MODEL,
        messages=messages,
        iteration=model_count,
        tools_used=tools_used,
        tool_chain=tool_chain,
        tainted=tainted,
        reason="从最后一条已提交的步骤继续调用模型",
    )


__all__ = [
    "ACTION_AWAIT_CONFIRMATION",
    "ACTION_CALL_MODEL",
    "ACTION_COMPLETED",
    "ACTION_EXECUTE_TOOLS",
    "ACTION_NEEDS_REVIEW",
    "PendingTool",
    "ResumeBlockedError",
    "ResumePlan",
    "build_resume_plan",
]
