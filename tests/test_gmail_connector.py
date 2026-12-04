from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from mail import db
from mail.connectors.gmail import (
    GmailClient,
    GmailConfig,
    authorization_url,
    sync_gmail,
)
from mail.insight import compute_context, recompute_events

NOW_MS = int(datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _message(
    message_id: str,
    *,
    subject: str,
    sender: str,
    labels: list[str],
    snippet: str,
) -> dict:
    return {
        "id": message_id,
        "threadId": f"thread-{message_id}",
        "labelIds": labels,
        "snippet": snippet,
        "internalDate": str(NOW_MS),
        "payload": {
            "headers": [
                {"name": "From", "value": sender},
                {"name": "To", "value": "me@example.com"},
                {"name": "Subject", "value": subject},
                {"name": "Date", "value": "Fri, 04 Dec 2026 09:00:00 +0800"},
            ]
        },
    }


def test_authorization_url_has_offline_and_scope() -> None:
    config = GmailConfig(client_id="cid", client_secret="secret")
    url = authorization_url(config, "verifier", "state")
    params = parse_qs(urlparse(url).query)
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert params["access_type"] == ["offline"]
    assert params["prompt"] == ["consent"]
    assert "gmail.readonly" in params["scope"][0]
    assert params["code_challenge_method"] == ["S256"]


@pytest.mark.asyncio
async def test_full_sync_and_alerts(tmp_path: Path) -> None:
    db_path = tmp_path / "email.db"
    db.initialize(db_path)
    db.save_oauth_token(
        db_path,
        provider="gmail",
        access_token="access",
        refresh_token="refresh",
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        scopes="gmail.readonly",
    )
    config = GmailConfig(client_id="cid", client_secret="secret")
    messages = {
        "m1": _message(
            "m1",
            subject="Contract renewal",
            sender="Boss <boss@example.com>",
            labels=["INBOX", "UNREAD", "IMPORTANT"],
            snippet="Please review the contract renewal before Friday.",
        ),
        "m2": _message(
            "m2",
            subject="Weekly newsletter",
            sender="news@example.com",
            labels=["INBOX"],
            snippet="This week in tech",
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/users/me/profile"):
            return httpx.Response(200, json={"historyId": "100", "emailAddress": "me@example.com"})
        if path.endswith("/users/me/messages"):
            return httpx.Response(200, json={"messages": [{"id": "m1"}, {"id": "m2"}]})
        if "/users/me/messages/" in path:
            message_id = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json=messages[message_id])
        return httpx.Response(404, text=path)

    async with GmailClient(
        config, db_path, transport=httpx.MockTransport(handler)
    ) as client:
        result = await sync_gmail(db_path, days=30, client=client)

    assert result["mode"] == "full"
    assert result["fetched"] == 2
    assert "email:attention:m1" in result["events"]
    assert result["context"]["unread"] == 1
    assert result["context"]["important_unread"] == 1

    rows = db.list_emails(db_path)
    assert len(rows) == 2
    assert rows[0]["source_item_id"] in {"m1", "m2"}

    acked = db.ack_events(db_path, ["email:attention:m1"])
    assert acked["acked"] == ["email:attention:m1"]
    assert db.list_unacked_events(db_path) == []


@pytest.mark.asyncio
async def test_incremental_history_sync(tmp_path: Path) -> None:
    db_path = tmp_path / "email.db"
    db.initialize(db_path)
    db.save_oauth_token(
        db_path,
        provider="gmail",
        access_token="access",
        refresh_token="refresh",
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        scopes="gmail.readonly",
    )
    db.update_sync_state(
        db_path, source="gmail", cursor="100", status="ok"
    )
    config = GmailConfig(client_id="cid", client_secret="secret")
    message = _message(
        "m3",
        subject="Invoice due",
        sender="Finance <finance@example.com>",
        labels=["INBOX", "UNREAD"],
        snippet="Invoice is due today",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/users/me/history"):
            return httpx.Response(
                200,
                json={
                    "historyId": "101",
                    "history": [{"messagesAdded": [{"message": {"id": "m3"}}]}],
                },
            )
        if "/users/me/messages/" in path:
            return httpx.Response(200, json=message)
        return httpx.Response(404, text=path)

    async with GmailClient(
        config, db_path, transport=httpx.MockTransport(handler)
    ) as client:
        result = await sync_gmail(db_path, days=30, client=client)

    assert result["mode"] == "incremental"
    assert result["fetched"] == 1
    assert db.get_sync_state(db_path)["cursor"] == "101"
    assert "email:attention:m3" in result["events"]


def test_context_and_rules_are_deterministic(tmp_path: Path) -> None:
    db_path = tmp_path / "email.db"
    db.initialize(db_path)
    db.upsert_email(
        db_path,
        message=_message(
            "m4",
            subject="合同续签",
            sender="finance@example.com",
            labels=["INBOX", "UNREAD"],
            snippet="请在周五前确认合同续签。",
        ),
        has_attachment=True,
    )
    context = compute_context(db_path)
    assert context["unread"] == 1
    assert context["summary"].startswith("1 封未读")
    events = recompute_events(db_path)
    assert events[0]["event_id"] == "email:attention:m4"
    assert events[0]["severity"] == "high"
