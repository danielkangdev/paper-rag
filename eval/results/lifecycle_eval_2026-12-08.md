# Lifecycle evaluation (2026-12-08)

17 enterprise documents, embedding model `BAAI/bge-small-en-v1.5`, embedded Qdrant.

| Run | Wall time (s) | Indexed | Skipped | Chunks embedded | Vectors reused |
|---|---:|---:|---:|---:|---:|
| Cold import | 2.66 | 17 | 0 | 56 | 0 |
| Re-import, nothing changed | 0.28 | 0 | 17 | 0 | 0 |
| Re-import after editing 5 documents | 0.63 | 5 | 12 | 5 | 13 |
| Forced full rebuild | 1.75 | 17 | 0 | 56 | 0 |

Fault injection: 102 trials (6 fault points x 17 documents).

| Fault point | Trials | Readers consistent during fault | Recovered by reconcile | Repair p50 (ms) |
|---|---:|---:|---:|---:|
| embed | 17 | 17 | 17 | 114.6 |
| upsert | 17 | 17 | 17 | 128.6 |
| crash_before_flip | 17 | 17 | 17 | 71.3 |
| cleanup | 17 | 17 | 17 | 33.7 |
| delete | 17 | 17 | 17 | 90.1 |
| acl_payload | 17 | 17 | 17 | 57.7 |
| **all** | 102 | 102 | 102 | |
