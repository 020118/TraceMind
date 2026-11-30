"""Multi-Agent parallel subagent orchestration package for TraceMind."""

from agent.multi_agent.orchestrator import (
    SubagentOrchestrator,
    SubagentResult,
    SubagentSpec,
)
from agent.multi_agent.tool import SpawnSubagentsTool, register_multi_agent_tools

__all__ = [
    "SpawnSubagentsTool",
    "SubagentOrchestrator",
    "SubagentResult",
    "SubagentSpec",
    "register_multi_agent_tools",
]
