# Retrieval ablation (2026-12-19T06:52:04)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.676 | 0.741 | 0.461 | 0.520 | 56 ms | 75 ms |
| `sparse` | 0.815 | 0.898 | 0.622 | 0.681 | 14 ms | 24 ms |
| `hybrid` | 0.787 | 0.815 | 0.565 | 0.620 | 97 ms | 123 ms |
| `hybrid_rerank` | 0.824 | 0.889 | 0.583 | 0.656 | 7699 ms | 13084 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.148** (paired bootstrap 95% CI [+0.037, +0.260], 1000 resamples over 54 questions).

54 answerable questions / 59 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
