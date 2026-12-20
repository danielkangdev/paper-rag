# Retrieval ablation (2026-12-19T08:09:37)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.676 | 0.759 | 0.473 | 0.535 | 44 ms | 51 ms |
| `sparse` | 0.806 | 0.907 | 0.619 | 0.685 | 13 ms | 20 ms |
| `hybrid` | 0.787 | 0.815 | 0.565 | 0.623 | 55 ms | 66 ms |
| `hybrid_rerank` | 0.833 | 0.889 | 0.581 | 0.655 | 3526 ms | 4280 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.130** (paired bootstrap 95% CI [+0.037, +0.241], 1000 resamples over 54 questions).

54 answerable questions / 59 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
