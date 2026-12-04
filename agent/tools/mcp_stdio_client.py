""" MCP stdio 客户端（方案B）—— 通过子进程连接标准 MCP Server

与 mcp_client.py 的区别：
    mcp_client.py           → 自定义 REST 协议（自己定义的 HTTP 接口）
    mcp_stdio_client.py     → 标准 MCP 协议（JSON-RPC over stdio）

使用方式：
    # 1. 启动 MCP Server 子进程，注册所有工具
    server = await MCPStdioServer.create(
        command="uvx",
        args=["amap-mcp-server"],
        env={"AMAP_MAPS_API_KEY": "你的Key"},
    )
    count = await server.register_tools(registry)

    # 2. 使用完毕时关闭
    await server.close()

    # 3. 快捷方式：一行注册
    count = await register_mcp_stdio(
        registry,
        command="uvx",
        args=["amap-mcp-server"],
        env={"AMAP_MAPS_API_KEY": "你的Key"},
    )
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.tools.base import BaseTool, ToolRegistry

logger = logging.getLogger(__name__)


# ── MCP 工具代理 ──────────────────────────────────────

class MCPStdioProxyTool(BaseTool):
    """标准 MCP 协议的远程工具代理

    通过 ClientSession 调用远程 MCP Server 的工具。
    与 MCPProxyTool（mcp_client.py）的区别：
        - 使用 JSON-RPC over stdio（标准 MCP 协议）
        - 生命周期由 MCPStdioServer 管理
    """

    def __init__(
        self,
        session: ClientSession,
        tool_meta: dict,
        *,
        remote_name: str | None = None,
    ):
        """
        session:    已初始化的 MCP ClientSession
        tool_meta:  工具定义字典，包含 name/description/inputSchema
        remote_name: MCP Server 上的原始工具名（prefix 只影响本地注册名）
        """
        self._session = session
        self.name = tool_meta.get("name", "unknown")
        self._remote_name = remote_name or self.name
        self.description = tool_meta.get("description", "")
        self._params = (
            tool_meta.get("inputSchema")
            or tool_meta.get("input_schema")
            or {"type": "object", "properties": {}}
        )

    @property
    def parameters(self) -> dict:
        return self._params

    async def execute(self, **kwargs: Any) -> str:
        """通过 MCP JSON-RPC 调用远程工具"""
        logger.info("MCP(stdio) 调用: %s %s", self._remote_name, kwargs)
        try:
            result = await self._session.call_tool(self._remote_name, kwargs)
        except Exception as e:
            logger.exception("MCP(stdio) 工具调用失败: %s", self._remote_name)
            return f"工具 '{self.name}' 调用失败: {e}"

        # 解析标准 CallToolResult 的 content 数组
        if result.isError:
            texts = [_extract_text(item) for item in result.content]
            return f"错误: {'; '.join(texts)}"

        texts = [_extract_text(item) for item in result.content]
        return "\n".join(texts)

    def __repr__(self) -> str:
        return f"MCPStdioProxyTool(name={self.name!r})"


def _unwrap_tool_value(value: Any) -> Any:
    """FastMCP wraps a tool's return value as ``{"result": value}``."""
    if isinstance(value, dict) and set(value.keys()) == {"result"}:
        return value["result"]
    return value


def _extract_text(item: Any) -> str:
    """从 MCP content item 中提取文本"""
    if hasattr(item, "text"):
        return item.text
    if isinstance(item, dict):
        return item.get("text", str(item))
    return str(item)


# ── MCP Server 生命周期管理 ────────────────────────────

class MCPStdioServer:
    """管理一个 MCP Server 的子进程生命周期

    用法：
        server = await MCPStdioServer.create("uvx", ["amap-mcp-server"], env={...})
        try:
            await server.register_tools(registry)
            # ... agent 运行期间保持 server 存活 ...
        finally:
            await server.close()
    """

    def __init__(self) -> None:
        self._session: ClientSession | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._ready_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._startup_error: BaseException | None = None

    @classmethod
    async def create(
        cls,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> MCPStdioServer:
        """创建并初始化 MCP 连接。

        stdio_client / ClientSession 使用 anyio task group，进入和退出必须
        发生在同一个 task 中；因此这里用一个长期运行的 runner task 持有
        上下文，调用方只持有 session 引用。
        """
        self = cls()
        server_params = StdioServerParameters(
            command=command,
            args=args or [],
            env=env,
            cwd=cwd,
        )
        self._runner_task = asyncio.create_task(
            self._run_stdio(server_params, command, args or []),
            name=f"mcp-stdio:{command}",
        )
        await self._ready_event.wait()
        if self._startup_error is not None:
            error = self._startup_error
            try:
                await self._runner_task
            except BaseException:
                pass
            raise RuntimeError(f"MCP Server 初始化失败: {error}") from error
        return self

    async def _run_stdio(
        self,
        server_params: StdioServerParameters,
        command: str,
        args: list[str],
    ) -> None:
        try:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    init_result = await session.initialize()
                    self._session = session
                    server_info = getattr(init_result, "serverInfo", None) or {}
                    logger.info(
                        "MCP Server 已连接: %s %s | %s",
                        command,
                        " ".join(args),
                        server_info,
                    )
                    self._ready_event.set()
                    await self._stop_event.wait()
        except BaseException as exc:
            self._startup_error = exc
            self._ready_event.set()
            raise
        finally:
            self._session = None

    async def list_tools(self) -> list[dict]:
        """获取 MCP Server 的所有工具定义"""
        if not self._session:
            logger.error("MCP Server 未初始化")
            return []

        try:
            result = await self._session.list_tools()
            raw_tools = getattr(result, "tools", result) if hasattr(result, "tools") else result
            return [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "inputSchema": t.inputSchema or {"type": "object", "properties": {}},
                }
                for t in raw_tools
            ]
        except Exception as e:
            logger.exception("MCP list_tools 失败")
            return []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        """调用 MCP 工具并返回结构化结果。

        - 优先返回 ``structuredContent``；
        - 否则拼接 text content，并尝试按 JSON 解析；
        - ``isError`` 时抛出 RuntimeError，让上层连接池重连/记录。
        """
        if self._session is None:
            raise RuntimeError("MCP Server 未初始化")
        call = self._session.call_tool(name, arguments or {})
        result = await asyncio.wait_for(call, timeout=timeout) if timeout else await call
        if getattr(result, "isError", False):
            texts = [_extract_text(item) for item in (result.content or [])]
            raise RuntimeError("; ".join(texts) or f"MCP tool failed: {name}")
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            return _unwrap_tool_value(structured)
        text = "\n".join(_extract_text(item) for item in (result.content or []))
        if not text:
            return ""
        try:
            return _unwrap_tool_value(json.loads(text))
        except (json.JSONDecodeError, TypeError):
            return text

    async def register_tools(
        self,
        registry: ToolRegistry,
        prefix: str = "",
        *,
        risk: str = "external-side-effect",
        source_name: str = "stdio",
    ) -> int:
        """将该 MCP Server 的所有工具注册到 ToolRegistry

        参数:
            registry:    ToolRegistry 实例
            prefix:      工具名前缀（可选；只影响本地注册名）
            risk:        注册到本地工具目录的 risk 元数据
            source_name: 工具来源名（通常为 MCP server 名）

        返回:
            成功注册的工具数量
        """
        if not self._session:
            logger.error("MCP Server 未初始化，无法注册工具")
            return 0

        tools_meta = await self.list_tools()
        if not tools_meta:
            logger.warning("MCP Server 没有返回任何工具")
            return 0

        count = 0
        for meta in tools_meta:
            name = meta.get("name", "")
            if not name:
                continue

            if prefix:
                meta = {**meta, "name": f"{prefix}{name}"}

            tool = MCPStdioProxyTool(
                self._session, meta, remote_name=name
            )
            registry.register(
                tool,
                risk=risk,
                source_type="mcp",
                source_name=source_name,
            )
            count += 1

        logger.info(
            "MCP(stdio) 同步完成: %d 个工具已注册", count,
        )
        return count

    async def close(self) -> None:
        """关闭 MCP 连接，终止子进程。"""
        task = self._runner_task
        if task is None:
            return
        self._stop_event.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if self._startup_error is None:
                logger.warning("MCP Server 关闭时出现错误: %s", exc)
        finally:
            self._runner_task = None
            self._session = None
            logger.info("MCP Server 已关闭")

    async def __aenter__(self) -> MCPStdioServer:
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()

    def __repr__(self) -> str:
        return f"MCPStdioServer(session={'alive' if self._session else 'closed'})"


# ── 快捷注册函数 ──────────────────────────────────────

async def register_mcp_stdio(
    registry: ToolRegistry,
    command: str,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    prefix: str = "",
) -> MCPStdioServer:
    """快捷方式：连接 MCP Server 并注册所有工具

    返回 MCPStdioServer 实例，调用方需要在程序退出时 close()。

    示例：
        server = await register_mcp_stdio(
            registry,
            command="uvx",
            args=["amap-mcp-server"],
            env={"AMAP_MAPS_API_KEY": "xxx"},
        )
        # ... 运行 agent ...
        await server.close()
    """
    server = await MCPStdioServer.create(command, args, env)
    await server.register_tools(registry, prefix=prefix)
    return server


def _load_server_configs(workspace: Path) -> dict[str, dict[str, Any]]:
    path = Path(workspace) / "mcp_servers.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("读取 mcp_servers.json 失败: %s", exc)
        return {}
    servers = data.get("servers") if isinstance(data, dict) else None
    return servers if isinstance(servers, dict) else {}


async def register_passive_mcp_servers(
    registry: ToolRegistry,
    workspace: Path,
) -> list[MCPStdioServer]:
    """Read workspace/mcp_servers.json and register passive tools.

    Each server can opt out with ``"passive": false``. Tools are namespaced by
    default (``server__tool``) so multiple MCP servers do not collide in the
    shared ToolRegistry.
    """
    servers: list[MCPStdioServer] = []
    for name, raw_config in _load_server_configs(workspace).items():
        if not isinstance(raw_config, dict):
            continue
        if not bool(raw_config.get("passive", True)):
            continue
        command = raw_config.get("command", [])
        if isinstance(command, str):
            command = shlex.split(command)
        if not command:
            logger.warning("MCP Server %s 缺少 command，跳过", name)
            continue
        env = {
            str(key): str(value)
            for key, value in dict(raw_config.get("env") or {}).items()
        }
        cwd = raw_config.get("cwd")
        prefix = str(raw_config.get("prefix", f"{name}__"))
        risk = str(raw_config.get("risk", "external-side-effect"))
        server: MCPStdioServer | None = None
        try:
            server = await MCPStdioServer.create(
                str(command[0]),
                [str(item) for item in command[1:]],
                env=env,
                cwd=str(cwd) if cwd else None,
            )
            count = await server.register_tools(
                registry,
                prefix=prefix,
                risk=risk,
                source_name=name,
            )
            servers.append(server)
            logger.info(
                "[passive-mcp] %s registered %d tools (prefix=%s)",
                name,
                count,
                prefix,
            )
        except Exception as exc:
            logger.warning("[passive-mcp] %s 注册失败: %s", name, exc)
            if server is not None:
                try:
                    await server.close()
                except Exception:
                    pass
    return servers
