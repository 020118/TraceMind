from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from health import db
from health.connectors.huawei_cloud import (
    HuaweiCloudClient,
    HuaweiConfig,
    authorization_url,
    parse_sleep_records,
    parse_step_polymerize,
    sync_huawei_health,
)

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)


def _ns(value: datetime) -> int:
    return int(value.timestamp() * 1_000_000_000)


def _ms(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def _sleep_payload() -> dict:
    records = []
    for offset in range(4, 0, -1):
        end = NOW - timedelta(days=offset)
        start = end - timedelta(hours=7)
        records.append(
            {
                "id": f"sleep-{offset}",
                "startTime": _ns(start),
                "endTime": _ns(end),
                "value": [
                    {"fieldName": "all_sleep_time", "longValue": 330},
                    {"fieldName": "sleep_score", "integerValue": 70 + offset},
                ],
            }
        )
    return {"healthRecords": records}


def _steps_payload() -> dict:
    start = NOW - timedelta(hours=8)
    return {
        "sampleSets": [
            {
                "startTime": _ms(start),
                "endTime": _ms(NOW),
                "samplePoints": [
                    {"startTime": _ms(start), "value": 1200},
                    {"startTime": _ms(start + timedelta(hours=1)), "value": 800},
                ],
            }
        ]
    }


def test_authorization_url_contains_pkce_and_scopes() -> None:
    config = HuaweiConfig(
        client_id="client-id",
        client_secret="secret",
        scopes="openid https://www.huawei.com/healthkit/sleep.read",
    )
    url = authorization_url(config, "verifier", "state-123")
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    assert parsed.netloc == "oauth-login.cloud.huawei.com"
    assert params["client_id"] == ["client-id"]
    assert params["state"] == ["state-123"]
    assert params["code_challenge_method"] == ["S256"]
    assert "sleep.read" in params["scope"][0]


def test_parse_sleep_and_steps() -> None:
    sleep = parse_sleep_records(_sleep_payload())
    assert len(sleep) == 4
    assert sleep[0]["metric"] == "sleep_hours"
    assert sleep[0]["value"] == 5.5
    assert sleep[0]["attributes"]["sleep_score"] == 74

    steps = parse_step_polymerize(_steps_payload())
    assert len(steps) == 1
    assert steps[0]["metric"] == "steps"
    assert steps[0]["value"] == 2000


@pytest.mark.asyncio
async def test_sync_writes_metrics_and_alerts(tmp_path: Path) -> None:
    db_path = tmp_path / "health.db"
    db.initialize(db_path)
    db.save_oauth_token(
        db_path,
        provider="huawei_health",
        access_token="access",
        refresh_token="refresh",
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        scopes="openid",
    )
    config = HuaweiConfig(client_id="client-id", client_secret="secret")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/healthRecords"):
            return httpx.Response(200, json=_sleep_payload())
        if request.url.path.endswith("/sampleSet:polymerize"):
            return httpx.Response(200, json=_steps_payload())
        return httpx.Response(404, text=f"unexpected {request.url}")

    transport = httpx.MockTransport(handler)
    async with HuaweiCloudClient(config, db_path, transport=transport) as client:
        result = await sync_huawei_health(db_path, days=7, client=client)

    assert result["metrics"] == 5
    assert result["sleep_records"] == 4
    assert result["step_days"] == 1
    assert "health:sleep-short:2026-12-03" in result["events"]
    assert result["context"]["sleep_hours"] == 5.5
    assert result["context"]["steps_today"] == 2000

    rows = db.list_metrics(db_path, metric_name="sleep_hours")
    assert len(rows) == 4


@pytest.mark.asyncio
async def test_expired_token_is_refreshed(tmp_path: Path) -> None:
    db_path = tmp_path / "health.db"
    db.initialize(db_path)
    db.save_oauth_token(
        db_path,
        provider="huawei_health",
        access_token="old",
        refresh_token="refresh-token",
        expires_at=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        scopes="openid",
    )
    config = HuaweiConfig(client_id="client-id", client_secret="secret")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth-login.cloud.huawei.com":
            calls.append("token")
            return httpx.Response(
                200,
                json={
                    "access_token": "new-access",
                    "refresh_token": "new-refresh",
                    "expires_in": 3600,
                },
            )
        return httpx.Response(404)

    async with HuaweiCloudClient(
        config, db_path, transport=httpx.MockTransport(handler)
    ):
        pass

    token = db.load_oauth_token(db_path, "huawei_health")
    assert token is not None
    assert token["access_token"] == "new-access"
    assert token["refresh_token"] == "new-refresh"
    assert calls == ["token"]
