from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.rag.service import RAGService
from agent.rag.store import SQLiteRAGStore
from api.app import create_app


def _make_runtime(workspace: Path, *, with_rag: bool = True):
    rag_service = None
    if with_rag:
        store = SQLiteRAGStore(workspace / "rag.db")
        store.initialize()
        rag_service = RAGService(workspace=workspace, store=store, embedder=None)

    async def _noop():
        return None

    return SimpleNamespace(
        workspace=workspace,
        rag_service=rag_service,
        session_manager=None,
        agent_loop=None,
        provider=None,
        task_journal=None,
        config=None,
        start=_noop,
        stop=_noop,
    )


def test_knowledge_search_returns_ranked_hits(tmp_path: Path):
    doc = tmp_path / "architecture.md"
    doc.write_text(
        "# ResilientLLMProvider\n\n"
        "The circuit breaker transitions between CLOSED, OPEN and HALF_OPEN states.\n\n"
        "## Single-Flight Cache\n\n"
        "Identical concurrent prompts share a single upstream LLM call.\n",
        encoding="utf-8",
    )
    runtime = _make_runtime(tmp_path, with_rag=True)
    import asyncio

    asyncio.run(runtime.rag_service.ingest_file("architecture.md"))

    app = create_app(runtime_factory=lambda: runtime)
    with TestClient(app) as client:
        resp = client.post("/v1/knowledge/search", json={"query": "ResilientLLMProvider circuit breaker", "top_k": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "ResilientLLMProvider circuit breaker"
        assert data["total"] >= 1
        assert data["latency_ms"] >= 0
        top_hit = data["hits"][0]
        assert top_hit["source_path"] == "architecture.md"
        assert top_hit["score"] > 0
        assert top_hit["keyword_score"] > 0
        assert "circuit breaker" in top_hit["text"].lower()


def test_knowledge_search_validation_and_unavailable(tmp_path: Path):
    runtime_ok = _make_runtime(tmp_path, with_rag=True)
    with TestClient(create_app(runtime_factory=lambda: runtime_ok)) as client_ok:
        assert client_ok.post("/v1/knowledge/search", json={"query": ""}).status_code == 422
        assert client_ok.post("/v1/knowledge/search", json={"query": "   "}).status_code == 400

    runtime_none = _make_runtime(tmp_path, with_rag=False)
    with TestClient(create_app(runtime_factory=lambda: runtime_none)) as client_none:
        assert client_none.post("/v1/knowledge/search", json={"query": "hello"}).status_code == 503
