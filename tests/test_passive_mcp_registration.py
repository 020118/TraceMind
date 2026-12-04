from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.tools.base import ToolRegistry
from agent.tools.mcp_stdio_client import register_passive_mcp_servers

ROOT = Path(__file__).resolve().parents[1]

_FAKE_SERVER = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake-passive")


@mcp.tool()
def echo(text: str) -> str:
    return f"echo:{text}"


if __name__ == "__main__":
    mcp.run()
'''


@pytest.mark.asyncio
async def test_passive_mcp_registration_namespaces_and_calls_remote_tool(
    tmp_path: Path,
) -> None:
    script = tmp_path / "fake_passive_server.py"
    script.write_text(_FAKE_SERVER, encoding="utf-8")
    (tmp_path / "mcp_servers.json").write_text(
        json.dumps(
            {
                "servers": {
                    "fake": {
                        "command": [sys.executable, str(script)],
                        "cwd": str(ROOT),
                        "prefix": "fake__",
                        "risk": "read-only",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    registry = ToolRegistry()
    servers = await register_passive_mcp_servers(registry, tmp_path)
    try:
        tool = registry.get("fake__echo")
        assert tool is not None
        metadata = registry.get_metadata("fake__echo")
        assert metadata is not None
        assert metadata.risk == "read-only"
        assert metadata.source_type == "mcp"
        assert metadata.source_name == "fake"
        assert await tool.execute(text="hi") == "echo:hi"
    finally:
        for server in servers:
            await server.close()


@pytest.mark.asyncio
async def test_passive_mcp_registration_can_be_disabled_per_server(
    tmp_path: Path,
) -> None:
    script = tmp_path / "fake_passive_server.py"
    script.write_text(_FAKE_SERVER, encoding="utf-8")
    (tmp_path / "mcp_servers.json").write_text(
        json.dumps(
            {
                "servers": {
                    "fake": {
                        "command": [sys.executable, str(script)],
                        "passive": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    registry = ToolRegistry()
    servers = await register_passive_mcp_servers(registry, tmp_path)
    assert servers == []
    assert registry.get("fake__echo") is None
