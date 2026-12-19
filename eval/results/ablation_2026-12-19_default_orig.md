# Retrieval ablation (2026-12-19T08:45:40)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.345 | 0.489 | 0.315 | 0.317 | 32 ms | 35 ms |
| `sparse` | 0.371 | 0.470 | 0.475 | 0.369 | 10 ms | 18 ms |
| `hybrid` | 0.432 | 0.576 | 0.422 | 0.407 | 41 ms | 48 ms |
| `hybrid_rerank` | 0.496 | 0.667 | 0.609 | 0.523 | 3436 ms | 4066 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.178** (paired bootstrap 95% CI [+0.102, +0.258], 1000 resamples over 44 questions).

44 answerable questions / 121 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
