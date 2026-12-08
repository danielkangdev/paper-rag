# Retrieval ablation (2026-12-08T03:47:02)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.345 | 0.489 | 0.315 | 0.317 | 34 ms | 41 ms |
| `sparse` | 0.371 | 0.470 | 0.475 | 0.369 | 13 ms | 16 ms |
| `hybrid` | 0.432 | 0.576 | 0.422 | 0.407 | 45 ms | 51 ms |
| `hybrid_rerank` | 0.496 | 0.667 | 0.609 | 0.523 | 2734 ms | 3477 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.178** (paired bootstrap 95% CI [+0.102, +0.258], 1000 resamples over 44 questions).

44 answerable questions / 121 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
