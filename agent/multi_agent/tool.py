"""Tool wrapper exposing parallel multi-agent fan-out to the main AgentLoop."""

from __future__ import annotations

import json
import time
from typing import Any

from agent.multi_agent.orchestrator import SubagentOrchestrator, SubagentSpec
from agent.tools.base import BaseTool, ToolRegistry

_MAX_SUBAGENTS_PER_CALL = 6


class SpawnSubagentsTool(BaseTool):
    """Fan out multiple independent research/analysis/review subagents in parallel."""

    name = "spawn_subagents"
    description = (
        "并行启动多个只读子 Agent（最多 6 个），同时分头调研不同主题、分析多个代码模块"
        "或从不同视角审阅代码，最后汇总结构化结果。适用于可拆分为独立子任务的高并发调研与分析。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "description": "要并行执行的子任务列表（1 到 6 项）",
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {
                            "type": "string",
                            "description": "子 Agent 角色名，如“安全审计员”、“前端架构分析师”",
                        },
                        "goal": {
                            "type": "string",
                            "description": "该子 Agent 需要独立完成的具体目标",
                        },
                        "profile": {
                            "type": "string",
                            "enum": ["research", "analyst", "reviewer"],
                            "description": "只读工具权限配置：research(联网+知识库+读文件) / analyst(代码与Git分析) / reviewer(代码审查)",
                        },
                        "context": {
                            "type": "string",
                            "description": "可选：传给该子 Agent 的补充背景",
                        },
                    },
                    "required": ["role", "goal"],
                },
            },
            "prefer_fast_model": {
                "type": "boolean",
                "description": "是否优先使用轻量快速模型并行执行，默认 true",
            },
        },
        "required": ["tasks"],
    }

    def __init__(self, orchestrator: SubagentOrchestrator) -> None:
        self._orchestrator = orchestrator

    async def execute(
        self,
        tasks: list[dict[str, Any]],
        prefer_fast_model: bool = True,
        **_: Any,
    ) -> str:
        if not isinstance(tasks, list) or not tasks:
            return "错误: tasks 必须是非空数组。"

        specs: list[SubagentSpec] = []
        for idx, item in enumerate(tasks[:_MAX_SUBAGENTS_PER_CALL]):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip() or f"子代理-{idx + 1}"
            goal = str(item.get("goal", "")).strip()
            if not goal:
                continue
            specs.append(
                SubagentSpec(
                    role=role[:60],
                    goal=goal[:2000],
                    profile=str(item.get("profile", "research")).strip() or "research",
                    context=str(item.get("context", "")).strip()[:2000],
                )
            )

        if not specs:
            return "错误: 没有有效的子任务（每个子任务必须包含非空 goal）。"

        started = time.perf_counter()
        results = await self._orchestrator.run_parallel(
            specs, prefer_fast_model=bool(prefer_fast_model)
        )
        wall_ms = int((time.perf_counter() - started) * 1000)
        sum_ms = sum(r.duration_ms for r in results)

        payload = {
            "total": len(results),
            "succeeded": sum(1 for r in results if r.status == "succeeded"),
            "failed": sum(1 for r in results if r.status != "succeeded"),
            "wall_time_ms": wall_ms,
            "cumulative_agent_ms": sum_ms,
            "parallel_speedup_ms": max(0, sum_ms - wall_ms),
            "results": [r.to_dict() for r in results],
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)


def register_multi_agent_tools(
    registry: ToolRegistry,
    *,
    provider: Any,
    default_model: str,
    light_provider: Any = None,
    light_model: str = "",
    max_concurrency: int = 4,
    timeout_seconds: float = 45.0,
) -> SubagentOrchestrator:
    """Register the parallel multi-agent orchestrator tool on a ToolRegistry."""
    orchestrator = SubagentOrchestrator(
        provider=provider,
        light_provider=light_provider,
        parent_tools=registry,
        default_model=default_model,
        light_model=light_model,
        max_concurrency=max_concurrency,
        timeout_seconds=timeout_seconds,
    )
    registry.register(
        SpawnSubagentsTool(orchestrator),
        risk="read-only",
        always_on=True,
        aliases=("多Agent并行", "并发研究", "并行分析", "子代理", "multi-agent"),
    )
    return orchestrator
