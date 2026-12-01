from __future__ import annotations

import pytest

from eval.benchmark_suite import render_benchmark_markdown, run_full_benchmark


@pytest.mark.asyncio
async def test_unified_benchmark_suite_meets_quantitative_slos():
    report = await run_full_benchmark()

    # 1. RAG retrieval accuracy & speed
    assert report["rag"]["recall_at_5"] >= 0.80
    assert report["rag"]["mrr"] >= 0.70

    # 2. Multi-Agent parallel speedup
    assert report["multi_agent"]["success_rate"] == 1.0
    assert report["multi_agent"]["speedup_x"] >= 2.2

    # 3. High-concurrency LLM resilience & Single-Flight deduplication
    assert report["llm_resilience"]["failover_success_rate"] == 1.0
    assert report["llm_resilience"]["upstream_calls"] == 6
    assert report["llm_resilience"]["upstream_saved_pct"] == 75.0

    # 4. Python sandbox security precision & recall
    assert report["sandbox"]["attack_block_rate"] == 1.0
    assert report["sandbox"]["benign_pass_rate"] == 1.0
    assert report["sandbox"]["security_f1"] == 1.0

    # 5. Tool routing accuracy
    assert report["tool_routing"]["top3_accuracy"] >= 0.80

    md = render_benchmark_markdown(report)
    assert "Executive Scorecard" in md
    assert "Recall@5" in md
    assert "Speedup" in md
