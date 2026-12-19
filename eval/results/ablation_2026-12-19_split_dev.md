# Retrieval ablation (2026-12-19T08:06:00)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.676 | 0.759 | 0.473 | 0.535 | 39 ms | 45 ms |
| `sparse` | 0.806 | 0.907 | 0.619 | 0.685 | 14 ms | 22 ms |
| `hybrid` | 0.787 | 0.815 | 0.565 | 0.623 | 53 ms | 62 ms |
| `hybrid_rerank` | 0.880 | 0.944 | 0.758 | 0.789 | 2851 ms | 3237 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.185** (paired bootstrap 95% CI [+0.074, +0.296], 1000 resamples over 54 questions).

54 answerable questions / 59 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
