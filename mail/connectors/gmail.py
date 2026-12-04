"""Gmail REST connector with OAuth, metadata sync and incremental history."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import time
import uuid
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from mail import db
from mail.insight import compute_context, recompute_events

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_API_BASE = "https://gmail.googleapis.com/gmail/v1"
PROVIDER = "gmail"
SOURCE = "gmail"
DEFAULT_SCOPES = "openid email https://www.googleapis.com/auth/gmail.readonly"
METADATA_HEADERS = ("From", "To", "Subject", "Date")


class GmailAuthError(RuntimeError):
    """OAuth token missing, expired, or rejected."""


class GmailAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Gmail API {status_code}: {message[:800]}")
        self.status_code = status_code


@dataclass(frozen=True)
class GmailConfig:
    client_id: str
    client_secret: str
    redirect_uri: str = "http://127.0.0.1:8765/oauth/google/callback"
    scopes: str = DEFAULT_SCOPES
    api_base: str = DEFAULT_API_BASE
    use_pkce: bool = True

    @classmethod
    def from_env(cls) -> "GmailConfig":
        client_id = os.environ.get("GMAIL_CLIENT_ID", "").strip()
        client_secret = os.environ.get("GMAIL_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise GmailAuthError("缺少 GMAIL_CLIENT_ID / GMAIL_CLIENT_SECRET")
        use_pkce = os.environ.get("GMAIL_USE_PKCE", "1").strip().lower()
        return cls(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=os.environ.get(
                "GMAIL_REDIRECT_URI",
                "http://127.0.0.1:8765/oauth/google/callback",
            ),
            scopes=os.environ.get("GMAIL_SCOPES", DEFAULT_SCOPES),
            api_base=os.environ.get("GMAIL_API_BASE", DEFAULT_API_BASE).rstrip("/"),
            use_pkce=use_pkce not in {"0", "false", "no"},
        )


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _iso_after(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _is_expired(expires_at: str, *, skew_seconds: int = 60) -> bool:
    try:
        expires = datetime.fromisoformat(expires_at)
    except ValueError:
        return True
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires <= datetime.now(timezone.utc) + timedelta(seconds=skew_seconds)


def save_token(db_path: str | Path, token: dict[str, Any]) -> None:
    access = str(token.get("access_token") or "")
    if not access:
        raise GmailAuthError("OAuth 响应缺少 access_token")
    db.save_oauth_token(
        db_path,
        provider=PROVIDER,
        access_token=access,
        refresh_token=str(token.get("refresh_token") or ""),
        expires_at=_iso_after(int(token.get("expires_in") or 3600)),
        scopes=str(token.get("scope") or ""),
    )


def load_token(db_path: str | Path) -> dict[str, Any] | None:
    return db.load_oauth_token(db_path, PROVIDER)


def authorization_url(config: GmailConfig, verifier: str, state: str) -> str:
    params = {
        "response_type": "code",
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "scope": config.scopes,
        "state": state,
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
    }
    if config.use_pkce:
        params["code_challenge"] = _b64url(
            hashlib.sha256(verifier.encode("ascii")).digest()
        )
        params["code_challenge_method"] = "S256"
    return f"{AUTH_URL}?{urlencode(params)}"


class _CallbackHandler(BaseHTTPRequestHandler):
    code = ""
    state = ""
    error = ""

    def do_GET(self) -> None:  # noqa: N802
        params = parse_qs(urlparse(self.path).query)
        type(self).code = (params.get("code") or [""])[0]
        type(self).state = (params.get("state") or [""])[0]
        type(self).error = (params.get("error") or [""])[0]
        body = (
            "<html><body><h2>Gmail authorization complete</h2>"
            "<p>You can close this window and return to the terminal.</p>"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        return


def _exchange_code(
    config: GmailConfig, code: str, verifier: str
) -> dict[str, Any]:
    data = {
        "grant_type": "authorization_code",
        "client_id": config.client_id,
        "client_secret": config.client_secret,
        "code": code,
        "redirect_uri": config.redirect_uri,
    }
    if config.use_pkce:
        data["code_verifier"] = verifier
    response = httpx.post(TOKEN_URL, data=data, timeout=30)
    if response.status_code >= 400:
        raise GmailAuthError(f"token exchange failed: {response.text[:500]}")
    return response.json()


def run_oauth_flow(
    config: GmailConfig,
    *,
    db_path: str | Path | None = None,
    timeout_seconds: int = 300,
    open_browser: bool = True,
) -> dict[str, Any]:
    parsed = urlparse(config.redirect_uri)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise GmailAuthError("redirect_uri 必须是本机 http loopback 地址")
    port = parsed.port or 80
    verifier = _b64url(secrets.token_bytes(32))
    state = secrets.token_urlsafe(24)
    url = authorization_url(config, verifier, state)
    print("Open this URL to authorize Gmail:")
    print(url)
    if open_browser:
        webbrowser.open(url)

    handler = type(
        "_BoundCallback",
        (_CallbackHandler,),
        {"code": "", "state": "", "error": ""},
    )
    server = HTTPServer((parsed.hostname or "127.0.0.1", port), handler)
    server.timeout = 5
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            server.handle_request()
            if handler.error:
                raise GmailAuthError(handler.error)
            if handler.code:
                if handler.state != state:
                    raise GmailAuthError("OAuth state 不匹配")
                break
        else:
            raise GmailAuthError("等待 Google OAuth 回调超时")
    finally:
        server.server_close()

    token = _exchange_code(config, handler.code, verifier)
    save_token(db.resolve_db_path(db_path), token)
    return token


async def refresh_token(
    config: GmailConfig,
    db_path: str | Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    current = load_token(db_path)
    if current is None or not current.get("refresh_token"):
        raise GmailAuthError("没有 refresh_token，请先运行 auth")
    data = {
        "grant_type": "refresh_token",
        "client_id": config.client_id,
        "client_secret": config.client_secret,
        "refresh_token": current["refresh_token"],
    }
    async with httpx.AsyncClient(timeout=30, transport=transport) as client:
        response = await client.post(TOKEN_URL, data=data)
    if response.status_code >= 400:
        raise GmailAuthError(f"refresh failed: {response.text[:500]}")
    token = response.json()
    token["refresh_token"] = token.get("refresh_token") or current["refresh_token"]
    save_token(db_path, token)
    return token


# ── Gmail API client ─────────────────────────────────────────────────────────


class GmailClient:
    def __init__(
        self,
        config: GmailConfig,
        db_path: str | Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.db_path = db.resolve_db_path(db_path)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "GmailClient":
        self._client = httpx.AsyncClient(
            base_url=self.config.api_base,
            headers={"Content-Type": "application/json"},
            timeout=40,
            transport=self._transport,
        )
        await self.ensure_token()
        return self

    async def __aexit__(self, *_args: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("GmailClient 必须在 async context 中使用")
        return self._client

    async def ensure_token(self) -> str:
        token = load_token(self.db_path)
        if token is None or not token.get("access_token"):
            raise GmailAuthError("没有 Gmail token，请先运行 auth")
        if _is_expired(str(token.get("expires_at") or "")):
            token = await refresh_token(
                self.config, self.db_path, transport=self._transport
            )
        return str(token["access_token"])

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        client = self._require_client()
        token = await self.ensure_token()
        headers = {"Authorization": f"Bearer {token}"}
        response = await client.request(method, path, headers=headers, **kwargs)
        if response.status_code == 401:
            await refresh_token(
                self.config, self.db_path, transport=self._transport
            )
            token = await self.ensure_token()
            headers["Authorization"] = f"Bearer {token}"
            response = await client.request(method, path, headers=headers, **kwargs)
        if response.status_code >= 400:
            raise GmailAPIError(response.status_code, response.text)
        try:
            return response.json()
        except ValueError:
            return {"raw": response.text}

    async def get_profile(self) -> dict[str, Any]:
        return await self._request("GET", "/users/me/profile")

    async def list_messages(
        self, *, days: int = 30, page_token: str = "", max_results: int = 100
    ) -> dict[str, Any]:
        params: list[tuple[str, str]] = [
            ("q", f"newer_than:{max(1, days)}d"),
            ("maxResults", str(max(1, min(max_results, 500)))),
        ]
        if page_token:
            params.append(("pageToken", page_token))
        return await self._request("GET", "/users/me/messages", params=params)

    async def get_message_metadata(self, message_id: str) -> dict[str, Any]:
        params: list[tuple[str, str]] = [("format", "metadata")]
        params.extend(("metadataHeaders", header) for header in METADATA_HEADERS)
        return await self._request(
            "GET", f"/users/me/messages/{message_id}", params=params
        )

    async def get_message_full(self, message_id: str) -> dict[str, Any]:
        return await self._request(
            "GET", f"/users/me/messages/{message_id}", params=[("format", "full")]
        )

    async def history_list(
        self, start_history_id: str, *, max_results: int = 100
    ) -> dict[str, Any]:
        params: list[tuple[str, str]] = [
            ("startHistoryId", str(start_history_id)),
            ("maxResults", str(max(1, min(max_results, 500)))),
        ]
        params.extend(
            ("historyTypes", item)
            for item in ("messageAdded", "labelAdded", "labelRemoved")
        )
        return await self._request("GET", "/users/me/history", params=params)

    async def dump(self, *, days: int = 7, limit: int = 5) -> Any:
        listing = await self.list_messages(days=days, max_results=limit)
        messages = []
        for item in (listing.get("messages") or [])[:limit]:
            message_id = str(item.get("id") or "")
            if message_id:
                messages.append(await self.get_message_metadata(message_id))
        return {"listing": listing, "messages": messages}


# ── Sync ─────────────────────────────────────────────────────────────────────


def _has_attachment(message: dict[str, Any]) -> bool:
    def walk(node: Any) -> bool:
        if isinstance(node, dict):
            if node.get("filename"):
                return True
            return any(walk(value) for value in node.values())
        if isinstance(node, list):
            return any(walk(value) for value in node)
        return False

    return walk(message.get("payload") or {})


def _history_message_ids(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
    changed: list[str] = []
    deleted: list[str] = []
    for history in payload.get("history") or []:
        if not isinstance(history, dict):
            continue
        for key in ("messagesAdded", "labelsAdded", "labelsRemoved"):
            for item in history.get(key) or []:
                message = (item or {}).get("message") or {}
                if message.get("id"):
                    changed.append(str(message["id"]))
        for item in history.get("messagesDeleted") or []:
            message = (item or {}).get("message") or {}
            if message.get("id"):
                deleted.append(str(message["id"]))
    return list(dict.fromkeys(changed)), list(dict.fromkeys(deleted))


async def sync_gmail(
    db_path: str | Path,
    *,
    days: int = 30,
    user_id: str = db.DEFAULT_USER_ID,
    client: GmailClient | None = None,
) -> dict[str, Any]:
    own_client = client is None
    active = client or GmailClient(GmailConfig.from_env(), db_path)
    if own_client:
        await active.__aenter__()
    try:
        state = db.get_sync_state(db_path, user_id=user_id)
        history_id = str((state or {}).get("cursor") or "")
        fetched = 0
        mode = "incremental"
        if history_id:
            try:
                history = await active.history_list(history_id)
            except GmailAPIError as exc:
                if exc.status_code not in {404, 410}:
                    raise
                history_id = ""
        if history_id:
            changed, deleted = _history_message_ids(history)
            for message_id in changed[:200]:
                message = await active.get_message_metadata(message_id)
                db.upsert_email(
                    db_path,
                    user_id=user_id,
                    source=SOURCE,
                    message=message,
                    has_attachment=_has_attachment(message),
                    importance="high"
                    if "IMPORTANT" in (message.get("labelIds") or [])
                    else "normal",
                )
                fetched += 1
            new_history_id = str(history.get("historyId") or history_id)
            db.update_sync_state(
                db_path,
                source=SOURCE,
                user_id=user_id,
                cursor=new_history_id,
                last_sync_at=datetime.now(timezone.utc).isoformat(),
                status="ok",
            )
        else:
            mode = "full"
            profile = await active.get_profile()
            page_token = ""
            pages = 0
            while pages < 10:
                listing = await active.list_messages(
                    days=days, page_token=page_token
                )
                for item in listing.get("messages") or []:
                    message_id = str(item.get("id") or "")
                    if not message_id:
                        continue
                    message = await active.get_message_metadata(message_id)
                    db.upsert_email(
                        db_path,
                        user_id=user_id,
                        source=SOURCE,
                        message=message,
                        has_attachment=_has_attachment(message),
                        importance="high"
                        if "IMPORTANT" in (message.get("labelIds") or [])
                        else "normal",
                    )
                    fetched += 1
                page_token = str(listing.get("nextPageToken") or "")
                pages += 1
                if not page_token:
                    break
            db.update_sync_state(
                db_path,
                source=SOURCE,
                user_id=user_id,
                cursor=str(profile.get("historyId") or ""),
                last_sync_at=datetime.now(timezone.utc).isoformat(),
                status="ok",
            )
        events = recompute_events(db_path, user_id=user_id)
        return {
            "mode": mode,
            "fetched": fetched,
            "events": [event["event_id"] for event in events],
            "context": compute_context(db_path, user_id=user_id),
        }
    except Exception as exc:
        db.update_sync_state(
            db_path,
            source=SOURCE,
            user_id=user_id,
            last_sync_at=datetime.now(timezone.utc).isoformat(),
            status=f"error: {str(exc)[:200]}",
        )
        raise
    finally:
        if own_client:
            await active.__aexit__(None, None, None)


# ── CLI ──────────────────────────────────────────────────────────────────────


async def _async_main(args: argparse.Namespace) -> int:
    db_path = db.resolve_db_path(args.db)
    if args.command == "auth":
        config = GmailConfig.from_env()
        token = run_oauth_flow(
            config, db_path=db_path, open_browser=not args.no_browser
        )
        print(f"saved token; scope={token.get('scope', '')}")
        return 0
    if args.command == "sync":
        config = GmailConfig.from_env()
        async with GmailClient(config, db_path) as client:
            result = await sync_gmail(db_path, days=args.days, client=client)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "dump":
        config = GmailConfig.from_env()
        async with GmailClient(config, db_path) as client:
            payload = await client.dump(days=args.days, limit=args.limit)
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            print(text)
        return 0
    if args.command == "status":
        token = load_token(db_path)
        if token is None:
            print("no token; run auth first")
            return 1
        print(
            json.dumps(
                {
                    "expires_at": token.get("expires_at"),
                    "scope": token.get("scopes"),
                    "context": compute_context(db_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gmail read-only connector")
    parser.add_argument("--db", default=str(db.resolve_db_path(None)))
    sub = parser.add_subparsers(dest="command", required=True)

    auth = sub.add_parser("auth", help="run Google OAuth and store tokens")
    auth.add_argument("--no-browser", action="store_true")

    sync = sub.add_parser("sync", help="sync Gmail metadata into email.db")
    sync.add_argument("--days", type=int, default=30)

    dump = sub.add_parser("dump", help="dump raw Gmail message metadata")
    dump.add_argument("--days", type=int, default=7)
    dump.add_argument("--limit", type=int, default=5)
    dump.add_argument("--out", default="")

    sub.add_parser("status", help="show token and context status")
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
