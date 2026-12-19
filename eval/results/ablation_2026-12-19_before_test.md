# Retrieval ablation (2026-12-19T08:19:04)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.580 | 0.735 | 0.478 | 0.529 | 44 ms | 52 ms |
| `sparse` | 0.778 | 0.796 | 0.593 | 0.630 | 11 ms | 20 ms |
| `hybrid` | 0.753 | 0.840 | 0.617 | 0.661 | 57 ms | 69 ms |
| `hybrid_rerank` | 0.796 | 0.864 | 0.611 | 0.665 | 3640 ms | 3995 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.130** (paired bootstrap 95% CI [+0.056, +0.216], 1000 resamples over 81 questions).

81 answerable questions / 89 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
