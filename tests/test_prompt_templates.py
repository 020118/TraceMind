from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app
from api.templates_store import PromptTemplateStore


def test_prompt_template_store_seeds_and_crud(tmp_path: Path):
    store = PromptTemplateStore(tmp_path / "templates.db")
    try:
        seeded = store.list_templates()
        assert len(seeded) >= 4
        assert any(t["slash_command"] == "/research" for t in seeded)

        created = store.create_template(
            title="周报生成器",
            prompt="根据本周提交记录生成周报：",
            slash_command="weekly",
            mode="fast",
        )
        assert created["slash_command"] == "/weekly"
        assert created["mode"] == "fast"
        assert created["is_builtin"] is False

        all_items = store.list_templates()
        assert any(t["id"] == created["id"] for t in all_items)

        assert store.delete_template(created["id"]) is True
        assert store.delete_template("nonexistent") is False
    finally:
        store.close()


def test_templates_api_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")

    class _DummyRuntime:
        ready = True
        workspace = tmp_path

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self) -> dict[str, Any]:
            return {"ready": True}

    app = create_app(runtime_factory=_DummyRuntime)
    with TestClient(app) as client:
        r_list = client.get("/v1/templates", headers={"X-API-Key": "k"})
        assert r_list.status_code == 200
        assert len(r_list.json()["templates"]) >= 4

        r_create = client.post(
            "/v1/templates",
            headers={"X-API-Key": "k"},
            json={
                "title": "PR 描述生成",
                "prompt": "帮我总结 git diff 写 PR 说明：",
                "slash_command": "/prdesc",
                "mode": "deep",
            },
        )
        assert r_create.status_code == 200
        tid = r_create.json()["id"]

        r_del = client.delete(f"/v1/templates/{tid}", headers={"X-API-Key": "k"})
        assert r_del.status_code == 200
        assert r_del.json()["deleted_template_id"] == tid
