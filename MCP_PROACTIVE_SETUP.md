# 主动 MCP 数据源配置

proactive_v2 支持通过标准 MCP over stdio 连接外部数据源。配置不在 `config.toml` 里，而在 Agent workspace 根目录：

```text
<workspace>/
  mcp_servers.json
  proactive_sources.json
```

`workspace` 是 `config.toml` 里的 `[runtime].workspace`，也可以用 `AGENT_WORKSPACE` 环境变量覆盖。

## 1. mcp_servers.json

描述如何启动 MCP Server：

```json
{
  "servers": {
    "health": {
      "command": ["python", "-m", "health.mcp_server"],
      "cwd": "/absolute/path/to/TraceMind",
      "env": {
        "HEALTH_DB": "/absolute/path/to/TraceMind/.agent_state/health.db"
      },
      "passive": true,
      "prefix": "health__",
      "risk": "read-only"
    }
  }
}
```

字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `command` | 是 | 可执行文件 + 参数；也接受单个字符串 |
| `env` | 否 | 传给子进程的环境变量；不要把真实 token 写进仓库 |
| `cwd` | 否 | 子进程工作目录 |
| `passive` | 否 | 是否把工具注册到被动 Agent 的 ToolRegistry；默认 `true` |
| `prefix` | 否 | 被动工具名前缀；默认 `<server>__`，避免多个 MCP Server 重名 |
| `risk` | 否 | 注册到工具目录的 risk；只读数据源建议 `read-only` |

当前使用标准 MCP 协议（JSON-RPC over stdio），不是自定义 REST。MCP Server 必须实现标准 `initialize` / `tools/list` / `tools/call`。

## 2. proactive_sources.json

描述每个 server 参与哪个主动通道：

```json
{
  "sources": [
    {
      "server": "health",
      "channel": "context",
      "get_tool": "get_context",
      "enabled": true
    },
    {
      "server": "health",
      "channel": "alert",
      "get_tool": "get_proactive_events",
      "ack_tool": "ack_event",
      "enabled": true
    }
  ]
}
```

字段：

| 字段 | 说明 |
|---|---|
| `server` | 对应 `mcp_servers.json` 的 key |
| `channel` | `context` / `alert` / `content` |
| `get_tool` | 拉取数据的工具名；context 默认 `get_context`，alert/content 默认 `get_proactive_events` |
| `ack_tool` | 推送成功后调用的回执工具，参数为 `{"event_ids": [...]}` |
| `poll_tool` | 可选；content 通道定时刷新工具 |
| `enabled` | 是否启用 |

说明：

- 同一个 server 可以同时出现在 `context` 和 `alert` 两个 source 中；
- 多个 `context` 源会被聚合；
- `alert` 事件必须返回 `kind="alert"`；
- `ack_tool` 按 server 去重，多个 source 共用同一个回执工具。

## 3. config.toml

启用主动循环：

```toml
[proactive]
enabled = true

[proactive.target]
channel = "telegram"
chat_id = "你的 chat_id"

[proactive.agent]
max_steps = 12
content_limit = 5
context_prob = 0.03
delivery_cooldown_hours = 1
```

测试阶段可以临时：

```toml
context_prob = 1.0
delivery_cooldown_hours = 0
```

## 4. MCP Server 契约

### get_context

返回 `list[dict]`，建议保持紧凑，避免把原始数据塞进 prompt：

```json
[
  {
    "available": true,
    "source": "health",
    "as_of": "2026-12-03T08:10:00+08:00",
    "freshness_minutes": 12,
    "sleep_hours": 6.4,
    "hrv_ms": 38,
    "hrv_baseline_28d": 49,
    "steps_today": 3200,
    "recovery": "low"
  }
]
```

### get_proactive_events

返回 `list[dict]`，事件必须包含 `kind="alert"`：

```json
[
  {
    "kind": "alert",
    "event_id": "hrv-low-2026-12-03",
    "title": "HRV 连续两天低于基线",
    "content": "过去两天 HRV 比 28 天基线低约 22%。",
    "severity": "medium",
    "suggested_tone": "关心但不要制造焦虑",
    "metrics": {
      "hrv_ms": 38,
      "baseline_ms": 49
    }
  }
]
```

### ack_event

```json
{"event_ids": ["hrv-low-2026-12-03"]}
```

`mcp_sources.py` 会自动补 `ack_server`，并在推送成功后调用对应 server 的 `ack_tool`。

## 5. 安全建议

- MCP Server 默认本地 stdio，只读数据库；
- OAuth token 由 Connector/MCP Server 持有，不传 LLM；
- 不要把 token 写进 `mcp_servers.json` 的明文 `env`；用系统密钥库或受保护的 env 文件；
- 原始健康/邮件数据不要直接进入 prompt，只返回聚合摘要；
- 第三方 MCP Server 视为不可信，限制其可访问的数据和工具。
