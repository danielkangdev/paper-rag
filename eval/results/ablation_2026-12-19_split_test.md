# Retrieval ablation (2026-12-19T08:23:28)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.580 | 0.735 | 0.478 | 0.529 | 37 ms | 42 ms |
| `sparse` | 0.778 | 0.796 | 0.593 | 0.630 | 14 ms | 18 ms |
| `hybrid` | 0.753 | 0.840 | 0.617 | 0.661 | 54 ms | 64 ms |
| `hybrid_rerank` | 0.833 | 0.852 | 0.737 | 0.756 | 2903 ms | 4513 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.117** (paired bootstrap 95% CI [+0.056, +0.192], 1000 resamples over 81 questions).

81 answerable questions / 89 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
