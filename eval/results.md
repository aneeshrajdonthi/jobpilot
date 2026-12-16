# JobPilot Evaluation Benchmark Results

- **Generated at:** `2026-12-16T14:29:09.144219+00:00`
- **Dataset:** `data\eval\jds.jsonl`
- **Coverage:** Total JDs: 2 | Primary targets (SDE-1/ML/AI): 2/2 (100%) | Breakdown: sde_1=0, ml_engineer=1, ai_engineer=1, backend_engineer=0, data_engineer=0, data_scientist=0
- **Retrieval Top-K:** `7`

## Summary Table

| Config | Model | Status | Skill P/R/F1 | Fit MAE | Spearman | Retrieval Hit | Grounded | Invalid JSON | Mean Latency | Tok/s | Cloud Share | Est. Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `4b_local` | `qwen3.5:4b` | completed | 0.90 / 0.94 / 0.92 | 8.80 | 0.00 | 100.0% | 100.0% | 0.0% | 36.87s | 7.2 | 0.0% | $0.0000 |
| `cloud` | — | skipped | — | — | — | — | — | — | — | — | — | — |
| `router` | `qwen3.5:4b` | completed | 0.90 / 0.94 / 0.92 | 8.10 | -1.00 | 100.0% | 100.0% | 0.0% | 40.70s | 7.1 | 0.0% | $0.0000 |

## Charts

![Quality & Grounding Metrics](charts/quality_metrics.png)

![Latency, Throughput & Cloud Share](charts/latency_throughput.png)

## Skipped Configurations

- `cloud` skipped: Skipped: no cloud API key configured in .env
