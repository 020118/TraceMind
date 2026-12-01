from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app


def test_eval_report_endpoint_returns_valid_shape(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")

    class _DummyRuntime:
        ready = True

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self) -> dict[str, Any]:
            return {"ready": True}

    app = create_app(runtime_factory=_DummyRuntime)
    with TestClient(app) as client:
        res = client.get("/v1/eval/report", headers={"X-API-Key": "k"})
        assert res.status_code == 200
        body = res.json()
        assert "available" in body
        assert "report" in body
