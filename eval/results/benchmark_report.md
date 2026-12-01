# TraceMind Quantitative Performance & Accuracy Benchmark Report

- **Generated**: 2026-12-01 03:19:48 UTC
- **Total Benchmark Time**: `689.3 ms`

## Executive Scorecard

| Dimension | Primary Accuracy / Reliability Metric | Primary Speed / Efficiency Metric | Status |
| --- | --- | --- | --- |
| **RAG Retrieval** | Recall@5: **100.0%** · MRR: **1.000** · NDCG@5: **1.000** | Cold P50: `0.4 ms` · Warm P50: `0.0 ms` (40.0x) | PASS |
| **Multi-Agent Parallel** | Success Rate: **100.0%** (4 agents) | Speedup: **3.6x** (`331.4 ms` → `91.96 ms`, eff 90.0%) | PASS |
| **High-Concurrency LLM** | Failover Success: **100.0%** | Throughput: **702.8 req/s** · Upstream Saved: **75.0%** · P95: `32.62 ms` | PASS |
| **Python Sandbox** | Block Rate: **100.0%** · Benign Pass: **100.0%** · F1: **1.000** | AST Reject P95: `0.24 ms` · Exec P50: `29.33 ms` | PASS |
| **Tool Discovery** | Top-1: **100.0%** · Top-3: **100.0%** · MRR: **1.000** | Lookup P95: `0.75 ms` (18 tools) | PASS |
