from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app
from api.memory_inspector import add_memory_item, delete_memory_item, list_memory_items


def test_memory_inspector_add_search_delete(tmp_path: Path):
    m1 = add_memory_item(tmp_path, content="用户喜欢简洁中文注释", layer="memory")
    m2 = add_memory_item(tmp_path, content="用户正在开发 TraceMind", layer="pending")

    all_items = list_memory_items(tmp_path)
    assert len(all_items) == 2
    assert any(i["id"] == m1["id"] for i in all_items)
    assert any(i["id"] == m2["id"] for i in all_items)

    filtered = list_memory_items(tmp_path, query="TraceMind")
    assert len(filtered) == 1
    assert filtered[0]["layer"] == "pending"

    assert delete_memory_item(tmp_path, m1["id"]) is True
    assert delete_memory_item(tmp_path, "mem_nonexistent") is False
    assert len(list_memory_items(tmp_path)) == 1


def test_memory_api_crud_endpoints(tmp_path: Path, monkeypatch):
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
        r_add = client.post(
            "/v1/memory/items",
            headers={"X-API-Key": "k"},
            json={"content": "偏爱使用 Docker 跑测试", "layer": "memory"},
        )
        assert r_add.status_code == 200
        mid = r_add.json()["id"]

        r_list = client.get("/v1/memory/items?q=Docker", headers={"X-API-Key": "k"})
        assert r_list.status_code == 200
        assert len(r_list.json()["items"]) == 1

        r_del = client.delete(f"/v1/memory/items/{mid}", headers={"X-API-Key": "k"})
        assert r_del.status_code == 200
        assert r_del.json()["deleted_memory_id"] == mid
