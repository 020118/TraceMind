from __future__ import annotations

import pytest

from eval.ab_comparison_eval import render_ab_markdown, run_ab_comparison


@pytest.mark.asyncio
async def test_before_after_ab_comparison_shows_measurable_lifts():
    report = await run_ab_comparison()
    ex = report["experiments"]

    # 1. RAG code-aware tokenizer + heading boost beats legacy baseline
    rag_acc = ex["rag_code_accuracy"]
    assert rag_acc["after"]["recall_at_1"] == 1.0
    assert rag_acc["after"]["recall_at_1"] > rag_acc["before"]["recall_at_1"]
    assert rag_acc["delta"]["mrr_delta"] > 0.5

    # 2. RAG query cache speeds up repeated queries
    rag_cache = ex["rag_query_cache_speed"]
    assert rag_cache["after"]["total_wall_ms"] < rag_cache["before"]["total_wall_ms"]
    assert rag_cache["delta"]["wall_speedup_x"] >= 1.5

    # 3. Multi-Agent parallel orchestrator beats sequential execution
    ma = ex["multi_agent_speedup"]
    assert ma["delta"]["speedup_x"] >= 2.2

    # 4. ResilientLLMProvider saves upstream calls & survives primary outage
    llm = ex["llm_high_concurrency"]
    assert llm["before"]["burst_upstream_calls"] == 30
    assert llm["after"]["burst_upstream_calls"] == 6
    assert llm["delta"]["upstream_calls_saved_pct"] == 80.0
    assert llm["before"]["outage_success_rate"] == 0.0
    assert llm["after"]["outage_success_rate"] == 1.0

    # 5. Hardened security + sandbox blocks 100% vs 0% pre-hardening baseline
    sec = ex["security_and_sandbox"]
    assert sec["before"]["block_rate"] == 0.0
    assert sec["after"]["block_rate"] == 1.0

    md = render_ab_markdown(report)
    assert "Before vs After" in md
    assert "改进前 (Before)" in md
    assert "改进后 (After)" in md
