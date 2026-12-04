# Synthetic Health MCP Demo

This package is a **development slice**, not a real watch connector. It seeds a
small SQLite database with deterministic sleep/HRV/resting-heart-rate/steps
data and exposes it through a standard MCP stdio server.

It lets you validate the whole proactive chain without OAuth or a real device:

```text
health.db -> health.mcp_server -> McpClientPool -> proactive_v2 Gateway
          -> Gate / Judge / Deliver -> ack_event
```

## 1. Seed data

```bash
python -m health.seed --db .agent_state/health.db
```

The seed generates seven days of data and two deterministic alerts:

- HRV below the 28-day baseline;
- short sleep.

## 2. Configure MCP

In the Agent workspace:

`mcp_servers.json`

```json
{
  "servers": {
    "health": {
      "command": ["python", "-m", "health.mcp_server"],
      "cwd": "/absolute/path/to/TraceMind",
      "env": {
        "HEALTH_DB": "/absolute/path/to/TraceMind/.agent_state/health.db"
      }
    }
  }
}
```

`proactive_sources.json`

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

## 3. Enable proactive in test mode

```toml
[proactive]
enabled = true

[proactive.target]
channel = "console"
chat_id = "local"

[proactive.agent]
context_prob = 1.0
delivery_cooldown_hours = 0
```

Run the app in console mode:

```bash
python main.py --no-telegram
```

## MCP tools

| Tool | Behavior |
|---|---|
| `get_context` | Latest sleep/HRV/resting HR/steps, baselines and recovery state |
| `get_proactive_events` | Deterministic unacknowledged alerts |
| `ack_event(event_ids)` | Marks alerts acknowledged; recomputation preserves the ack |
| `get_metric_series(metric, days)` | Recent points for passive conversation |

## Boundaries

- Data is synthetic and clearly marked `source="synthetic-health"`.
- This is not a medical device or diagnostic system.
- The next step is replacing `health.seed` with a real connector:
  - Oura/Fitbit/Withings OAuth API, or
  - Apple Health / Health Connect bridge posting into the same tables.

# Huawei Health Kit Cloud REST

`health.connectors.huawei_cloud` is the server-side connector. It uses HUAWEI ID
OAuth 2.0 and the Health Kit cloud API, so the phone brand does not matter for
the connector itself: as long as Huawei Health syncs the Fit 3 data to Huawei's
cloud, TraceMind can pull it. The phone still needs Huawei Health (and HMS Core
where required) to perform that sync.

## 1. Apply for access

1. Create an app in AppGallery Connect.
2. Apply for Health Service Kit and request the scopes you need:
   - `https://www.huawei.com/healthkit/sleep.read`
   - `https://www.huawei.com/healthkit/step.read`
   - add heart-rate/SpO2/stress scopes only after they are approved.
3. Configure the redirect URI, for example:
   `http://127.0.0.1:8765/oauth/huawei/callback`.
4. In Huawei Health, enable the Health Kit authorization switch for your app.

## 2. Configure credentials

```bash
export HUAWEI_HEALTH_CLIENT_ID=...
export HUAWEI_HEALTH_CLIENT_SECRET=...
export HUAWEI_HEALTH_REDIRECT_URI=http://127.0.0.1:8765/oauth/huawei/callback
export HUAWEI_HEALTH_SCOPES="openid https://www.huawei.com/healthkit/sleep.read https://www.huawei.com/healthkit/step.read"
# 如果华为 OAuth 不支持 PKCE，设为 0
export HUAWEI_HEALTH_USE_PKCE=1
```

Do not commit these values. Tokens are stored in the local `health.db` with
`0600` permissions; for production, move them to the OS keychain.

## 3. Authorize

```bash
python -m health.connectors.huawei_cloud \
  --db .agent_state/health.db auth
```

This opens the Huawei authorization page and listens on the loopback callback.

## 4. Inspect the real payload before trusting the mapper

```bash
python -m health.connectors.huawei_cloud \
  --db .agent_state/health.db dump --metric sleep --days 7 --out sleep.json
python -m health.connectors.huawei_cloud \
  --db .agent_state/health.db dump --metric steps --days 7 --out steps.json
```

Huawei's response shape can vary by API version. `parse_sleep_records` and
`parse_step_polymerize` are intentionally best-effort; inspect the dumped JSON
and adjust the field names/units if your account returns a different shape.

## 5. Sync

```bash
python -m health.connectors.huawei_cloud \
  --db .agent_state/health.db sync --days 7
```

This writes normalized `health_metrics` rows with `source="huawei_health"` and
recomputes demo alerts. The existing `health.mcp_server` then exposes the real
data through `get_context` / `get_proactive_events`.

## Boundaries

- The connector currently reads **sleep** and **steps** by default; heart rate,
  SpO2 and stress depend on the scopes your Huawei app is approved for.
- Huawei only returns data generated after the user grants authorization.
- The default parser assumes sleep durations are minutes; verify with `dump`.
- Region restrictions and scope approval are controlled by Huawei, not by
  TraceMind.
