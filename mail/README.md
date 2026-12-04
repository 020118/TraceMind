# Gmail Connector and Email MCP

This package implements the first read-only Gmail slice:

```text
Gmail API
  → mail.connectors.gmail (OAuth + metadata sync)
  → email.db (email_items)
  → mail.mcp_server (get_context / search_items / get_proactive_events / ack_event)
  → proactive_v2 (context + alert)
```

It deliberately does **not** read full message bodies by default, does not send
email, and does not modify labels.

## 1. Google Cloud setup

1. Create a Google Cloud project.
2. Enable the Gmail API.
3. Create an OAuth client (Desktop or Web).
4. Add the redirect URI:
   `http://127.0.0.1:8765/oauth/google/callback`
5. Add your Gmail account as a test user.
6. Request `https://www.googleapis.com/auth/gmail.readonly`.

Caveats:

- `gmail.readonly` is a restricted scope; production verification may be
  required.
- OAuth apps in testing mode can have short-lived refresh tokens; re-run
  `auth` if refresh fails.
- The connector never asks for send/modify scopes.

## 2. Environment

```bash
export GMAIL_CLIENT_ID=...
export GMAIL_CLIENT_SECRET=...
export GMAIL_REDIRECT_URI=http://127.0.0.1:8765/oauth/google/callback
export GMAIL_SCOPES="openid email https://www.googleapis.com/auth/gmail.readonly"
export GMAIL_USE_PKCE=1
export EMAIL_DB=/absolute/path/to/email.db
```

Optional:

```bash
export GMAIL_VIP_SENDERS="boss@example.com,finance@example.com"
```

## 3. Authorize and sync

```bash
python -m mail.connectors.gmail --db .agent_state/email.db auth
python -m mail.connectors.gmail --db .agent_state/email.db dump --days 7 --limit 5
python -m mail.connectors.gmail --db .agent_state/email.db sync --days 30
```

The first sync stores metadata for the last 30 days. Later syncs use Gmail
`historyId` and fall back to a full scan when the history cursor is invalid.

## 4. MCP configuration

`mcp_servers.json`:

```json
{
  "servers": {
    "email": {
      "command": ["python", "-m", "mail.mcp_server"],
      "cwd": "/absolute/path/to/TraceMind",
      "env": {"EMAIL_DB": "/absolute/path/to/email.db"}
    }
  }
}
```

`proactive_sources.json`:

```json
{
  "sources": [
    {
      "server": "email",
      "channel": "context",
      "get_tool": "get_context",
      "enabled": true
    },
    {
      "server": "email",
      "channel": "alert",
      "get_tool": "get_proactive_events",
      "ack_tool": "ack_event",
      "enabled": true
    }
  ]
}
```

## MCP tools

| Tool | Behavior |
|---|---|
| `get_context` | Unread/important counts, recent important subjects, sync freshness |
| `search_items(query, limit)` | Search locally synced metadata |
| `get_item(item_id)` | One email envelope; no body by default |
| `get_proactive_events` | Unacknowledged alerts from deterministic rules |
| `ack_event(event_ids)` | Mark alerts as delivered |

## Rules (first version)

- Important unread
- VIP sender (`GMAIL_VIP_SENDERS`)
- Subject/snippet keywords: invoice, contract, deadline, invoice, travel, etc.
- Unread for more than 24 hours

## Boundaries

- Metadata + snippet only; full bodies are not stored or sent to the LLM.
- No send, delete, archive or label modification.
- OAuth tokens live in `email.db` with `0600`; move them to a keychain for
  production.
- Passive Agent tool registration from `mcp_servers.json` is a separate
  integration step; this first slice targets the proactive path and MCP tools.
