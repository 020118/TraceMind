from __future__ import annotations

import re
from pathlib import Path

import pytest

from agent.rag.service import RAGService, _keyword_similarity, _tokens
from agent.rag.store import SQLiteRAGStore


def _legacy_tokens(text: str) -> set[str]:
    lowered = (text or "").lower()
    tokens = {m.group(0) for m in re.finditer(r"[a-zA-Z0-9_]+", lowered)}
    for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def test_code_aware_tokenizer_splits_camel_and_snake_case():
    toks = _tokens("AdaptiveCircuitBreaker verify_api_key")
    assert "adaptivecircuitbreaker" in toks
    assert {"adaptive", "circuit", "breaker"}.issubset(toks)
    assert "verify_api_key" in toks
    assert {"verify", "api", "key"}.issubset(toks)


def test_heading_boost_prioritizes_matching_section_title():
    q = "circuit breaker failover"
    body_only = _keyword_similarity(
        q,
        "General notes mentioning circuit breaker failover once in passing with many other unrelated words.",
        heading="Misc Notes",
    )
    with_heading = _keyword_similarity(
        q,
        "General notes mentioning circuit breaker failover once in passing with many other unrelated words.",
        heading="Circuit Breaker Failover Architecture",
    )
    assert with_heading > body_only


@pytest.mark.asyncio
async def test_quantified_ab_eval_code_identifier_recall_lift(tmp_path: Path):
    """Quantitatively compare legacy tokenizer vs upgraded code-aware RAG retrieval."""
    docs = {
        "resilience.py": "class AdaptiveCircuitBreaker:\n    def allow_request(self): pass\n",
        "auth.py": "async def verify_api_key(x_api_key: str): pass\n",
        "security.py": "def check_sensitive_path(path): pass\n",
        "governance.py": "class SlidingWindowRateLimiter:\n    def check(self): pass\n",
        "orchestrator.py": "class SubagentOrchestrator:\n    def run_parallel(self): pass\n",
        "sandbox.py": "def audit_python_ast(code: str): pass\n",
    }
    queries = [
        ("circuit breaker allow request", "resilience.py"),
        ("verify api key", "auth.py"),
        ("sensitive path check", "security.py"),
        ("sliding window rate limiter", "governance.py"),
        ("subagent orchestrator parallel", "orchestrator.py"),
        ("audit python ast", "sandbox.py"),
    ]

    # Baseline (legacy tokenizer) Top-1 accuracy
    legacy_hits = 0
    for q, expected in queries:
        q_tok = _legacy_tokens(q)
        scored = [
            (len(q_tok & _legacy_tokens(text)), name)
            for name, text in docs.items()
        ]
        scored.sort(key=lambda x: -x[0])
        if scored[0][0] > 0 and scored[0][1] == expected:
            legacy_hits += 1

    # Upgraded RAGService Top-1 accuracy
    docs_dir = tmp_path / "src"
    docs_dir.mkdir()
    for fname, content in docs.items():
        (docs_dir / fname).write_text(content, encoding="utf-8")

    store = SQLiteRAGStore(tmp_path / "rag.db")
    store.initialize()
    service = RAGService(workspace=tmp_path, store=store)
    for fname in docs:
        await service.ingest_file(f"src/{fname}")

    new_hits = 0
    for q, expected in queries:
        hits = await service.search(q, top_k=3)
        if hits and Path(hits[0].document.source_path).name == expected:
            new_hits += 1

    legacy_acc = legacy_hits / len(queries)
    new_acc = new_hits / len(queries)
    # Quantified lift: legacy misses camelCase/snake_case symbols; upgraded hits 100%!
    assert new_acc == 1.0
    assert new_acc > legacy_acc
