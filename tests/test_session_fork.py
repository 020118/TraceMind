from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app
from session.manager import SessionManager


def test_session_manager_fork_clones_prefix_independently(tmp_path: Path):
    mgr = SessionManager(tmp_path)
    try:
        src = mgr.get_or_create("api:orig")
        src.add_message("user", "第 1 句")
        src.add_message("assistant", "第 1 句回复")
        src.add_message("user", "第 2 句")
        src.add_message("assistant", "第 2 句回复")
        mgr.save(src)

        reloaded = mgr.get_or_create("api:orig")
        cutoff_seq = reloaded.messages[1]["seq"]

        forked = mgr.fork_session("api:orig", "api:branch-1", up_to_seq=cutoff_seq)
        assert len(forked.messages) == 2
        assert [m["content"] for m in forked.messages] == ["第 1 句", "第 1 句回复"]
        assert forked.metadata.get("forked_from") == "api:orig"
        assert "(分支)" in str(forked.metadata.get("title", ""))

        # Mutating the fork must not affect the original session.
        forked.add_message("user", "分支新方向")
        mgr.save(forked)
        assert len(mgr.get_or_create("api:orig").messages) == 4
        assert len(mgr.get_or_create("api:branch-1").messages) == 3
    finally:
        mgr.close()


def test_fork_session_api_endpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")
    mgr = SessionManager(tmp_path)
    src = mgr.get_or_create("api:s-orig")
    src.add_message("user", "你好")
    src.add_message("assistant", "你好！有什么可以帮你的？")
    src.add_message("user", "写个快排")
    mgr.save(src)
    cutoff_seq = mgr.get_or_create("api:s-orig").messages[1]["seq"]

    class _DummyRuntime:
        ready = True
        session_manager = mgr

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self) -> dict[str, Any]:
            return {"ready": True}

    app = create_app(runtime_factory=_DummyRuntime)
    try:
        with TestClient(app) as client:
            res = client.post(
                "/v1/sessions/s-orig/fork",
                headers={"X-API-Key": "k"},
                json={"up_to_seq": cutoff_seq},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["copied_messages"] == 2
            new_id = body["session"]["session_id"]
            assert new_id != "s-orig"
            assert "(分支)" in body["session"]["title"]
    finally:
        mgr.close()
