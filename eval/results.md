# JobPilot Evaluation Benchmark Results

- **Generated at:** `2026-12-18T18:16:03.752872+00:00`
- **Dataset:** `data\eval\jds.jsonl`
- **Coverage:** Total JDs: 30 | Primary targets (SDE-1/ML/AI): 21/30 (70%) | Breakdown: sde_1=7, ml_engineer=7, ai_engineer=7, backend_engineer=3, data_engineer=3, data_scientist=3
- **Retrieval Top-K:** `7`

## Summary Table

| Config | Model | Status | Skill P/R/F1 | Fit MAE | Spearman | Retrieval Hit | Grounded | Invalid JSON | Mean Latency | Tok/s | Cloud Share | Est. Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `4b_local` | `qwen3.5:4b` | completed | 0.29 / 0.67 / 0.39 | 18.90 | 0.52 | 72.4% | 90.0% | 0.0% | 128.77s | 2.4 | 0.0% | $0.0000 |
| `8b_local` | — | skipped | — | — | — | — | — | — | — | — | — | — |
| `cloud` | `gemini-2.5-flash` | completed | 0.40 / 0.76 / 0.51 | 16.36 | 0.63 | 73.3% | 100.0% | 0.0% | 3.26s | 79.7 | 100.0% | $0.0390 |
| `router` | `qwen3.5:4b` | completed | 0.33 / 0.70 / 0.44 | 20.37 | 0.54 | 73.3% | 93.3% | 0.0% | 24.12s | 11.2 | 67.0% | $0.0279 |

## Charts

![Quality & Grounding Metrics](charts/quality_metrics.png)

![Latency, Throughput & Cloud Share](charts/latency_throughput.png)

## Skipped Configurations

- `8b_local` skipped: Partial CPU/RAM offload on 4 GB VRAM at JARVIS_NUM_CTX=4096 exceeded 300s per-call timeout across JDs 1-5
