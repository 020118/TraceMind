from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app


def test_ab_eval_api_endpoints(monkeypatch):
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
        r_get = client.get("/v1/eval/ab", headers={"X-API-Key": "k"})
        assert r_get.status_code == 200
        assert r_get.json()["available"] is True

        r_run = client.post("/v1/eval/ab/run", headers={"X-API-Key": "k"})
        assert r_run.status_code == 200
        body = r_run.json()
        assert body["available"] is True
        ex = body["report"]["experiments"]
        assert ex["rag_code_accuracy"]["after"]["recall_at_1"] == 1.0
        assert ex["multi_agent_speedup"]["delta"]["speedup_x"] >= 2.2
