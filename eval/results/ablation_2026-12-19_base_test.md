# Retrieval ablation (2026-12-19T07:16:03)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.562 | 0.704 | 0.455 | 0.508 | 51 ms | 104 ms |
| `sparse` | 0.741 | 0.772 | 0.567 | 0.606 | 13 ms | 25 ms |
| `hybrid` | 0.710 | 0.809 | 0.566 | 0.616 | 66 ms | 102 ms |
| `hybrid_rerank` | 0.778 | 0.846 | 0.592 | 0.646 | 3965 ms | 5204 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.142** (paired bootstrap 95% CI [+0.062, +0.228], 1000 resamples over 81 questions).

81 answerable questions / 89 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_*.json`.
