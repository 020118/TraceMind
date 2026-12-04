"""Huawei Health Kit Cloud REST connector.

This connector is server-side: it uses HUAWEI ID OAuth 2.0 and the Health Kit
cloud API, so it does not require a companion Android app once the Huawei
Health app has synced the watch data to Huawei's cloud.

Official endpoints used (verify against the current Huawei docs before
publishing an app):

* authorize: https://oauth-login.cloud.huawei.com/oauth2/v3/authorize
* token:     https://oauth-login.cloud.huawei.com/oauth2/v3/token
* API base:  https://health-api.cloud.huawei.com/healthkit/v2

The default scopes intentionally cover only sleep and steps. Add additional
scopes after they are approved in the Huawei developer console.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import sys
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

from health import db
from health.insight import compute_context, recompute_events

AUTH_URL = "https://oauth-login.cloud.huawei.com/oauth2/v3/authorize"
TOKEN_URL = "https://oauth-login.cloud.huawei.com/oauth2/v3/token"
DEFAULT_API_BASE = "https://health-api.cloud.huawei.com/healthkit/v2"
PROVIDER = "huawei_health"
SOURCE = "huawei_health"
DEFAULT_SCOPES = (
    "openid "
    "https://www.huawei.com/healthkit/sleep.read "
    "https://www.huawei.com/healthkit/step.read"
)
SLEEP_DATA_TYPE = "com.huawei.health.record.sleep"
SLEEP_SUB_TYPE = "com.huawei.continuous.sleep.fragment"
STEPS_DATA_TYPE = "com.huawei.continuous.steps.delta"


class HuaweiAuthError(RuntimeError):
    """OAuth token missing, expired, or rejected."""


class HuaweiAPIError(RuntimeError):
    """Health Kit API returned a non-success response."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Huawei Health API {status_code}: {message}")
        self.status_code = status_code


@dataclass(frozen=True)
class HuaweiConfig:
    client_id: str
    client_secret: str
    redirect_uri: str = "http://127.0.0.1:8765/oauth/huawei/callback"
    scopes: str = DEFAULT_SCOPES
    api_base: str = DEFAULT_API_BASE
    use_pkce: bool = True

    @classmethod
    def from_env(cls) -> "HuaweiConfig":
        client_id = os.environ.get("HUAWEI_HEALTH_CLIENT_ID", "").strip()
        client_secret = os.environ.get("HUAWEI_HEALTH_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise HuaweiAuthError(
                "缺少 HUAWEI_HEALTH_CLIENT_ID / HUAWEI_HEALTH_CLIENT_SECRET"
            )
        use_pkce = os.environ.get("HUAWEI_HEALTH_USE_PKCE", "1").strip().lower()
        return cls(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=os.environ.get(
                "HUAWEI_HEALTH_REDIRECT_URI",
                "http://127.0.0.1:8765/oauth/huawei/callback",
            ),
            scopes=os.environ.get("HUAWEI_HEALTH_SCOPES", DEFAULT_SCOPES),
            api_base=os.environ.get(
                "HUAWEI_HEALTH_API_BASE", DEFAULT_API_BASE
            ).rstrip("/"),
            use_pkce=use_pkce not in {"0", "false", "no"},
        )


# ── OAuth / token storage ────────────────────────────────────────────────────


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
    db.initialize(db_path)
    access = str(token.get("access_token") or "")
    if not access:
        raise HuaweiAuthError("OAuth 响应缺少 access_token")
    expires_in = int(token.get("expires_in") or 3600)
    db.save_oauth_token(
        db_path,
        provider=PROVIDER,
        access_token=access,
        refresh_token=str(token.get("refresh_token") or ""),
        expires_at=_iso_after(expires_in),
        scopes=str(token.get("scope") or ""),
    )


def load_token(db_path: str | Path) -> dict[str, Any] | None:
    if not Path(db_path).expanduser().resolve().is_file():
        return None
    return db.load_oauth_token(db_path, PROVIDER)


def authorization_url(config: HuaweiConfig, verifier: str, state: str) -> str:
    params = {
        "response_type": "code",
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "scope": config.scopes,
        "state": state,
        "access_type": "offline",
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

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        type(self).code = (params.get("code") or [""])[0]
        type(self).state = (params.get("state") or [""])[0]
        type(self).error = (params.get("error") or [""])[0]
        body = (
            "<html><body><h2>Huawei Health authorization complete</h2>"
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


def run_oauth_flow(
    config: HuaweiConfig,
    *,
    db_path: str | Path | None = None,
    timeout_seconds: int = 300,
    open_browser: bool = True,
) -> dict[str, Any]:
    """Run the authorization-code + PKCE flow against a loopback callback."""
    parsed = urlparse(config.redirect_uri)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise HuaweiAuthError("redirect_uri 必须是本机 http loopback 地址")
    port = parsed.port or 80
    path = parsed.path or "/"

    verifier = _b64url(secrets.token_bytes(32))
    state = secrets.token_urlsafe(24)
    url = authorization_url(config, verifier, state)
    print("Open this URL to authorize Huawei Health:")
    print(url)
    if open_browser:
        webbrowser.open(url)

    handler = type("_BoundCallback", (_CallbackHandler,), {"code": "", "state": "", "error": ""})
    server = HTTPServer((parsed.hostname or "127.0.0.1", port), handler)
    server.timeout = 5
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            server.handle_request()
            if handler.error:
                raise HuaweiAuthError(handler.error)
            if handler.code:
                if handler.state != state:
                    raise HuaweiAuthError("OAuth state 不匹配，可能是重放请求")
                break
        else:
            raise HuaweiAuthError("等待 Huawei OAuth 回调超时")
    finally:
        server.server_close()

    token = _exchange_code(config, handler.code, verifier, redirect_uri=config.redirect_uri)
    save_token(db.resolve_db_path(db_path), token)
    return token


def _exchange_code(
    config: HuaweiConfig,
    code: str,
    verifier: str,
    *,
    redirect_uri: str,
) -> dict[str, Any]:
    data = {
        "grant_type": "authorization_code",
        "client_id": config.client_id,
        "client_secret": config.client_secret,
        "code": code,
        "redirect_uri": redirect_uri,
    }
    if config.use_pkce:
        data["code_verifier"] = verifier
    response = httpx.post(TOKEN_URL, data=data, timeout=30)
    if response.status_code >= 400:
        raise HuaweiAuthError(f"token exchange failed: {response.text[:500]}")
    return response.json()


async def refresh_token(
    config: HuaweiConfig,
    db_path: str | Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    current = load_token(db_path)
    if current is None or not current.get("refresh_token"):
        raise HuaweiAuthError("没有可用的 refresh_token，请先运行 auth")
    data = {
        "grant_type": "refresh_token",
        "client_id": config.client_id,
        "client_secret": config.client_secret,
        "refresh_token": current["refresh_token"],
    }
    async with httpx.AsyncClient(
        timeout=30, transport=transport
    ) as client:
        response = await client.post(TOKEN_URL, data=data)
    if response.status_code >= 400:
        raise HuaweiAuthError(f"refresh failed: {response.text[:500]}")
    token = response.json()
    token["refresh_token"] = token.get("refresh_token") or current["refresh_token"]
    save_token(db_path, token)
    return token


# ── API client ───────────────────────────────────────────────────────────────


class HuaweiCloudClient:
    def __init__(
        self,
        config: HuaweiConfig,
        db_path: str | Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.db_path = db.resolve_db_path(db_path)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "HuaweiCloudClient":
        self._client = httpx.AsyncClient(
            base_url=self.config.api_base,
            headers={
                "x-client-id": self.config.client_id,
                "x-version": "1",
                "Content-Type": "application/json",
            },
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
            raise RuntimeError("HuaweiCloudClient 必须在 async context 中使用")
        return self._client

    async def ensure_token(self) -> str:
        token = load_token(self.db_path)
        if token is None or not token.get("access_token"):
            raise HuaweiAuthError("没有 Huawei token，请先运行 python -m health.connectors.huawei_cloud auth")
        if _is_expired(str(token.get("expires_at") or "")):
            token = await refresh_token(
                self.config, self.db_path, transport=self._transport
            )
        return str(token["access_token"])

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        client = self._require_client()
        token = await self.ensure_token()
        headers = {"Authorization": f"Bearer {token}"}
        headers["x-caller-trace-id"] = uuid.uuid4().hex
        response = await client.request(method, path, headers=headers, **kwargs)
        if response.status_code == 401:
            await refresh_token(
                self.config, self.db_path, transport=self._transport
            )
            token = await self.ensure_token()
            headers["Authorization"] = f"Bearer {token}"
            response = await client.request(method, path, headers=headers, **kwargs)
        if response.status_code >= 400:
            raise HuaweiAPIError(response.status_code, response.text[:1000])
        try:
            return response.json()
        except ValueError:
            return {"raw": response.text}

    async def read_sleep(self, *, days: int = 7) -> Any:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=max(1, days))
        return await self._request(
            "GET",
            "/healthRecords",
            params={
                "startTime": str(int(start.timestamp() * 1_000_000_000)),
                "endTime": str(int(end.timestamp() * 1_000_000_000)),
                "dataType": SLEEP_DATA_TYPE,
                "subDataType": SLEEP_SUB_TYPE,
            },
        )

    async def read_steps(self, *, days: int = 7) -> Any:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=max(1, days))
        return await self._request(
            "POST",
            "/sampleSet:polymerize",
            json={
                "polymerizeWith": [{"dataTypeName": STEPS_DATA_TYPE}],
                "startTime": int(start.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
            },
        )

    async def dump(self, metric: str, *, days: int = 7) -> Any:
        if metric == "sleep":
            return await self.read_sleep(days=days)
        if metric == "steps":
            return await self.read_steps(days=days)
        raise ValueError(f"unsupported metric: {metric}")


# ── Normalization ────────────────────────────────────────────────────────────


def _to_datetime(value: Any) -> datetime | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    # Health records use nanoseconds; sample-set APIs use milliseconds.
    if abs(number) > 10**14:
        return datetime.fromtimestamp(number / 1_000_000_000, tz=timezone.utc)
    return datetime.fromtimestamp(number / 1000, tz=timezone.utc)


def _field_values(record: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for item in record.get("value") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("fieldName") or "").strip()
        if not name:
            continue
        for key in (
            "longValue",
            "integerValue",
            "floatValue",
            "doubleValue",
            "stringValue",
            "value",
        ):
            if key in item:
                values[name] = item[key]
                break
    for key, value in record.items():
        if key not in {"value", "startTime", "endTime"}:
            values.setdefault(key, value)
    return values


def _records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("healthRecords", "records", "data", "items"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return [payload] if payload else []


def _duration_hours(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    # Huawei sleep duration fields are normally minutes. Fall back to seconds
    # for providers that return raw seconds.
    if number > 24 * 60:
        return round(number / 3600, 2)
    return round(number / 60, 2)


def parse_sleep_records(payload: Any) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for record in _records(payload):
        fields = _field_values(record)
        duration = None
        for key in ("all_sleep_time", "sleep_time", "total_sleep_time"):
            duration = _duration_hours(fields.get(key))
            if duration is not None:
                break
        if duration is None:
            continue
        start = _to_datetime(record.get("startTime"))
        end = _to_datetime(record.get("endTime")) or start
        occurred = (end or start or datetime.now(timezone.utc)).isoformat()
        source_id = str(
            record.get("id")
            or record.get("recordId")
            or f"sleep-{int((end or start or datetime.now(timezone.utc)).timestamp())}"
        )
        metrics.append(
            {
                "metric": "sleep_hours",
                "value": duration,
                "unit": "hours",
                "occurred_at": occurred,
                "source_item_id": source_id,
                "attributes": {
                    "sleep_score": fields.get("sleep_score"),
                    "deep_sleep_time": fields.get("deep_sleep_time"),
                    "light_sleep_time": fields.get("light_sleep_time"),
                    "dream_time": fields.get("dream_time"),
                    "wakeup_count": fields.get("wakeup_count"),
                },
            }
        )
    return metrics


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item)


def parse_step_polymerize(payload: Any) -> list[dict[str, Any]]:
    """Best-effort parser for sample-set polymerize responses.

    Huawei's response shape can vary by API version. Keep the parser generic and
    use `dump` to inspect the raw payload before adjusting field mapping.
    """
    totals: dict[str, float] = {}
    for item in _walk_dicts(payload):
        value = None
        for key in ("value", "steps", "count", "longValue", "integerValue"):
            if key in item:
                try:
                    value = float(item[key])
                except (TypeError, ValueError):
                    value = None
                if value is not None:
                    break
        if value is None:
            continue
        stamp = item.get("startTime") or item.get("timestamp") or item.get("endTime")
        when = _to_datetime(stamp)
        if when is None:
            continue
        date_key = when.date().isoformat()
        totals[date_key] = totals.get(date_key, 0.0) + value

    metrics: list[dict[str, Any]] = []
    for date_key, total in sorted(totals.items()):
        metrics.append(
            {
                "metric": "steps",
                "value": total,
                "unit": "count",
                "occurred_at": f"{date_key}T23:59:59+00:00",
                "source_item_id": f"steps-{date_key}",
                "attributes": {},
            }
        )
    return metrics


# ── Sync ─────────────────────────────────────────────────────────────────────


async def sync_huawei_health(
    db_path: str | Path,
    *,
    days: int = 7,
    user_id: str = db.DEFAULT_USER_ID,
    client: HuaweiCloudClient | None = None,
) -> dict[str, Any]:
    own_client = client is None
    active = client or HuaweiCloudClient(HuaweiConfig.from_env(), db_path)
    if own_client:
        await active.__aenter__()
    try:
        sleep_payload = await active.read_sleep(days=days)
        step_payload = await active.read_steps(days=days)
        sleep_metrics = parse_sleep_records(sleep_payload)
        step_metrics = parse_step_polymerize(step_payload)
        metrics = sleep_metrics + step_metrics
        for metric in metrics:
            db.upsert_metric(
                db_path,
                user_id=user_id,
                source=SOURCE,
                metric_name=metric["metric"],
                value=metric["value"],
                unit=metric["unit"],
                occurred_at=metric["occurred_at"],
                source_item_id=metric["source_item_id"],
                attributes=metric.get("attributes") or {},
            )
        db.update_sync_state(
            db_path,
            source=SOURCE,
            user_id=user_id,
            cursor="",
            last_sync_at=datetime.now(timezone.utc).isoformat(),
            status="ok",
        )
        events = recompute_events(db_path, user_id=user_id)
        return {
            "metrics": len(metrics),
            "sleep_records": len(sleep_metrics),
            "step_days": len(step_metrics),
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
        config = HuaweiConfig.from_env()
        token = run_oauth_flow(
            config, db_path=db_path, open_browser=not args.no_browser
        )
        print(f"saved token; scope={token.get('scope', '')}")
        return 0
    if args.command == "sync":
        config = HuaweiConfig.from_env()
        async with HuaweiCloudClient(config, db_path) as client:
            result = await sync_huawei_health(
                db_path, days=args.days, client=client
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "dump":
        config = HuaweiConfig.from_env()
        async with HuaweiCloudClient(config, db_path) as client:
            payload = await client.dump(args.metric, days=args.days)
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
    parser = argparse.ArgumentParser(description="Huawei Health Kit Cloud REST connector")
    parser.add_argument("--db", default=str(db.resolve_db_path(None)))
    sub = parser.add_subparsers(dest="command", required=True)

    auth = sub.add_parser("auth", help="run HUAWEI ID OAuth and store tokens")
    auth.add_argument("--no-browser", action="store_true")

    sync = sub.add_parser("sync", help="sync cloud health data into health.db")
    sync.add_argument("--days", type=int, default=7)

    dump = sub.add_parser("dump", help="dump a raw Health Kit response")
    dump.add_argument("--metric", choices=("sleep", "steps"), required=True)
    dump.add_argument("--days", type=int, default=7)
    dump.add_argument("--out", default="")

    sub.add_parser("status", help="show token and context status")
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
