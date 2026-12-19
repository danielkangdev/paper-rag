# scirag

[![CI](https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![MCP: 9 tools](https://img.shields.io/badge/MCP-9%20tools-000000?logo=modelcontextprotocol&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20search-DC244C?logo=qdrant&logoColor=white)
![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5-003B57?logo=sqlite&logoColor=white)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-E6522C?logo=prometheus&logoColor=white)
[![Docker Compose](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)

Knowledge retrieval for people and AI agents, over research papers and internal documents (PDF, Markdown, text, meeting notes, chat logs). It uses hybrid retrieval (dense + BM25 + cross-encoder rerank), cites every claim as `[Title, §Section, p.N]`, refuses when the evidence is weak, and keeps working when any one of its dependencies fails. Runs on CPU.

On top of that core:

- **Knowledge lifecycle.** Content-hash change detection, versioned documents, incremental re-indexing that re-embeds only changed chunks, and a reconcile/repair tool that keeps SQLite and Qdrant consistent after partial failures.
- **Access control.** Users, groups and document-level ACLs, enforced while candidates are generated (Qdrant filter + FTS5 join) and re-checked in SQLite, so unauthorized text never reaches the reranker, the LLM or the response.
- **Feedback and observability.** Ratings linked to each query, negative feedback exported as eval candidates, usage stats per interface, and Prometheus metrics.
- **One service layer** behind a CLI, a REST API and 9 MCP tools.

Design notes and trade-offs: [`docs/DESIGN.md`](docs/DESIGN.md).

## Demo

![Terminal recording: an answer about Self-RAG with three page-level citations; a refusal for a question the papers do not cover; and the same salary search run as alice, who gets an on-call handbook, and as carol, who gets the salary bands](docs/img/demo.gif)

1. **Cited answer.** Every reference points to a paper, section and page.
2. **Refusal.** The papers don't cover the question, so it stops before calling the LLM.
3. **Permissions.** Carol is in finance and can read the salary bands. Alice is in engineering, so the same search never shows them to her. The company and its data are fictional.

Real output from the CLI, with colours added and waits cut. The latencies shown are on a laptop CPU and include loading the models, which every CLI call does again.

## Results at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/retrieval-dark.svg">
  <img alt="Recall@10 rises from 0.489 (dense) to 0.667 (hybrid + rerank); median latency rises from 20 ms to 2,542 ms" src="docs/img/retrieval-light.svg">
</picture>

Hybrid retrieval with reranking finds the most evidence, and the cross-encoder costs about 2.5 s per query on CPU. 44 questions over 31 papers; full table in [Retrieval ablation](#retrieval-ablation). A variant that ranks better on some questions and worse on others is described under [Tested alternative](#tested-alternative-scoring-the-whole-chunk).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[arXiv / PDF / Markdown /<br/>text / meeting / chat] --> H{SHA-256 same as<br/>readable version?}
        H -- yes --> SK[skip]
        H -- no --> B[parse: sections,<br/>pages for PDFs]
        B --> D[Chunker<br/>500 tok, 50 overlap,<br/>never crosses sections]
        D --> E[(SQLite registry<br/>source of truth:<br/>versions, ACLs, FTS5)]
        D --> F[embed changed chunks;<br/>reuse unchanged vectors] --> G[(Qdrant<br/>payload: version, acl)]
        G --> FL[flip readable version<br/>in one SQLite txn]
    end
    subgraph Query
        Q[question + caller principals] --> S1[FTS5 bm25<br/>joined to ACL + version]
        Q --> S2[dense kNN<br/>ACL payload filter]
        S1 --> R[RRF k=60]
        S2 --> R
        R --> HY[hydrate from SQLite:<br/>re-check version + ACL]
        HY --> RR[MiniLM-L6 cross-encoder<br/>top 30]
        RR --> AB{abstain?<br/>top-1 rerank score}
        AB -- no_evidence --> X[refuse, no LLM call]
        AB -- weak / confident --> EV[select ≤5 passages,<br/>≤3 per paper]
        EV --> L[LLM, cites E1..En]
        L --> CC[citation check<br/>drop bad ids, strip<br/>numeric/author-year]
        CC --> OUT["answer + [Paper, §Sec, p.N]"]
    end
    E -.-> S1
    G -.-> S2
    MCP[MCP: 9 tools,<br/>key from SCIRAG_API_KEY] --> SL
    API[REST: X-API-Key] --> SL
    CLI[CLI: operator or --user] --> SL
    SL[service layer:<br/>authn, authz, query log,<br/>metrics] --> Query
    SL --> Ingest
    REC[reconcile --repair] -.-> E
    REC -.-> G
```

## Retrieval ablation

Labels are (paper, verbatim quote) pairs, so they don't depend on chunking. A retrieved chunk counts as a hit when it belongs to the right paper and contains the quote. See [How the evaluation works](#how-the-evaluation-works).

<!-- ablation:start -->
| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.345 | 0.489 | 0.315 | 0.317 | 20 ms | 21 ms |
| `sparse` | 0.371 | 0.470 | 0.475 | 0.369 | 5 ms | 7 ms |
| `hybrid` | 0.432 | 0.576 | 0.422 | 0.407 | 24 ms | 27 ms |
| `hybrid_rerank` | 0.496 | 0.667 | 0.609 | 0.523 | 2542 ms | 2899 ms |

Recall@10, `hybrid_rerank` − `dense`: **+0.178** (paired bootstrap 95% CI [+0.102, +0.258], 1000 resamples over 44 questions).

44 answerable questions / 121 evidence quotes; corpus 31 papers / 797 chunks; embedding `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. Source: `eval/results/ablation_2026-11-16.json`.
<!-- ablation:end -->

**A negative result worth keeping.** The plan capped hybrid results at 2 chunks per paper, for diversity. Measured, the cap hurt: most questions need 2–3 passages from the *same* paper, and the cap pushed them below rank 10. Retrieval now runs uncapped (`retrieve.max_per_paper: 0`), and diversity is enforced only when choosing the ≤5 passages for the LLM (max 3 per paper).

<!-- cap:start -->
| Mode | Recall@10, cap 2 per paper | Recall@10, no cap | nDCG@10, cap 2 | nDCG@10, no cap |
| --- | ---: | ---: | ---: | ---: |
| `hybrid` | 0.292 | 0.576 | 0.245 | 0.407 |
| `hybrid_rerank` | 0.402 | 0.667 | 0.375 | 0.523 |

Source: `eval/results/ablation_2026-11-16_cap2.json` vs `eval/results/ablation_2026-11-16.json`.
<!-- cap:end -->

### Tested alternative: scoring the whole chunk

MiniLM reads at most 512 tokens, query included, and about a third of the chunks are longer than that, so their ends are never scored. A variant scores chunks over 180 words as two overlapping halves and keeps the better score ([MaxP, Dai & Callan 2019](https://arxiv.org/abs/1905.09217)), puts the paper title and section in front of each half, and scores the top 20 fused candidates instead of 30. The model is the same.

Its settings were chosen on 54 dev questions and [written down](eval/results/frozen_2026-12-19.md) before this test run:

<!-- split-rerank:start -->
| Question set | Metric | Default | Alternative | Difference [95% CI] | Better / worse |
| --- | --- | ---: | ---: | --- | ---: |
| drafted, test split (81) | Recall@5 | 0.796 | 0.833 | +0.037 [-0.025, +0.105] | 6 / 3 |
|  | Recall@10 | 0.864 | 0.852 | -0.012 [-0.062, +0.037] | 2 / 4 |
|  | MRR | 0.611 | 0.737 | +0.126 [+0.056, +0.200] | 26 / 10 |
|  | nDCG@10 | 0.665 | 0.756 | +0.091 [+0.032, +0.154] | 26 / 12 |
| original (44) | Recall@5 | 0.496 | 0.492 | -0.004 [-0.083, +0.068] | 7 / 7 |
|  | Recall@10 | 0.667 | 0.595 | -0.072 [-0.144, -0.008] | 2 / 9 |
|  | MRR | 0.609 | 0.580 | -0.029 [-0.095, +0.034] | 6 / 10 |
|  | nDCG@10 | 0.523 | 0.477 | -0.046 [-0.090, +0.001] | 11 / 23 |

Mode `hybrid_rerank`; paired bootstrap over questions. Sources: `eval/results/compare_2026-12-19_split_test.json`, `eval/results/compare_2026-12-19_split_orig.json`.
<!-- split-rerank:end -->

**The result is mixed, so it is an option and not the default.** On the new test questions the right passage ranks higher: the intervals for MRR and nDCG@10 exclude zero, while Recall@10 did not improve. On the original questions it loses Recall@10, and that interval excludes zero too.

One hypothesis: 73 of the 81 new test questions need one passage, while 42 of the 44 original ones have two or three labelled quotes, so the variant may be better at finding one answer and worse at collecting several passages. The test runs can't confirm this, because the sets also differ in other ways.

Each change was then tried alone on the dev questions, after the test runs:

<!-- ablate:start -->
| Candidates | Title + section | Halves | nDCG@10 | Recall@10 | one passage (49) | several (5) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 30 | no | no | 0.655 | 0.889 | 0.898 | 0.800 |
| 20 | no | no | 0.670 | 0.907 | 0.918 | 0.800 |
| 30 | yes | no | 0.712 | 0.926 | 0.939 | 0.800 |
| 20 | yes | no | 0.722 | 0.926 | 0.939 | 0.800 |
| 30 | no | yes | 0.728 | 0.944 | 0.959 | 0.800 |
| 20 | no | yes | 0.733 | 0.944 | 0.959 | 0.800 |
| 30 | yes | yes | 0.781 | 0.926 | 0.939 | 0.800 |
| 20 | yes | yes | 0.789 | 0.944 | 0.959 | 0.800 |

Dev split. Computed by `scripts/explore_dev.py` from cached reranker scores, not by the search pipeline. Only the first and last rows were also run through the pipeline, with the same result for every question (`ablation_2026-12-19_before_dev.json`, `ablation_2026-12-19_split_dev.json`). The last two columns are Recall@10 by number of passages needed. Source: `eval/results/ablate_rerank_2026-12-19_dev.json`.
<!-- ablate:end -->

Title and section, and the halves, each raise nDCG@10 on dev, and together they raise it most; going from 30 to 20 candidates matters little. The dev set can't test the hypothesis: only 5 of its questions need several passages, and their recall is the same in every row.

- **The new questions are machine-drafted and model-reviewed, not human-reviewed.** Their labels were corrected after one earlier test run of the default setup; the table scores both setups on the corrected labels. The corrections were made from the papers, without looking at retrieval results, and are [logged](eval/drafted_review_log.jsonl). The original 44 questions were used to develop the system, so they are not a clean held-out set. [More on both sets](docs/EVAL_SET.md).
- **Cost.** Up to 40 scored inputs per query against 30, though each split input is shorter. Latency is not measured yet: the result files contain timings, but the laptop was busy with other jobs.
- **Dev numbers are optimistic**, because dev chose the settings. They are in [`explore_dev_2026-12-19.md`](eval/results/explore_dev_2026-12-19.md), with everything that was tried.
- **To use it**, set `candidates: 20`, `add_context: true` and `split_long: true` under `reranker` in `config/default.yaml`. Its scores are different, so also set `aggregate: mean_top3` and the four thresholds given in that file's comment, under `abstain` (under `reranker` they would be silently ignored).

What did not help on dev: the newer `ettin-reranker-17m` and `-32m` models scored below MiniLM on the same input, and a weighted sum of normalized scores in place of RRF, other BM25 field weights, and mixing the first-stage score into the final order gave no gain worth keeping.

## Answer quality: baseline vs full system

<!-- answer-eval:start -->
| Metric | A: baseline (no abstention, no citation check) | B: full system |
| --- | ---: | ---: |
| Citation existence rate (cited ids exist in the evidence given) | 100.0% | 100.0% |
| Citation precision (cited chunk contains a gold quote) | 38.6% | 38.4% |
| Abstention success (unanswerable questions refused) | 100.0% | 100.0% |
| False refusal (answerable questions refused) | 0.0% | 0.0% |
| Ungrounded answer rate (LLM judge: ≥1 unsupported sentence) | 8.3% | 11.7% |
| LLM calls made for the 15 unanswerable questions | 15 | 0 |

Sentences the judge left unlabelled (excluded, never counted as unsupported): A 0, B 0. 45 answerable + 15 unanswerable questions; generator `gpt-4o-mini`, judge `gpt-4o`. Source: `eval/results/answer_eval_2026-11-16.json`.
<!-- answer-eval:end -->

**How to read this.** On this question set the full system does **not** measurably beat the baseline on groundedness. Configurations A and B use the same retrieval and prompt for answerable questions, so the gap between their ungrounded rates is run-to-run noise. The strict prompt already makes `gpt-4o-mini` decline questions the evidence doesn't cover, and it never cited a passage it wasn't given, so the citation check had nothing to remove. What abstention *does* buy is skipping the LLM call on unanswerable questions, at no measured cost in false refusals. Citation precision is a strict measure: a cited chunk only counts if it contains one of the 1–3 labelled quotes.

<!-- answer-v1:start -->
First run (`eval/results/answer_eval_2026-11-16_v1_weakhint.json`): with a prompt hint on weak evidence, B wrongly refused 15.6% of answerable questions; the `gpt-4o-mini` judge rated almost every sentence supported. Both were fixed before the run above (hint removed; judge switched, refusal sentences post-checked); see `eval/judge_prompt.md`.
<!-- answer-v1:end -->

Abstention calibration:
<!-- abstain:start -->
Signal: top-1 reranker score (chosen over the alternative by leave-one-out). `threshold_low` = **0.045** (in-sample: refuses 100.0% of unanswerable, wrongly refuses 0.0% of answerable; leave-one-out: 100.0% / 0.0%). Source: `eval/results/abstain_calibration.json`.
<!-- abstain:end -->

**That perfect score does not carry over to harder questions.** Most of the 15 original unanswerable questions are far off topic (weather, stock prices). The new set asks about real methods the papers don't explain and includes false premises, and there about half get past the threshold. Recalibrating on the dev split for the alternative reranker setup did not fix it:

<!-- abstain-update:start -->
| Questions | Signal (reranker score) | Threshold | Unanswerable refused | Answerable wrongly refused |
| --- | --- | ---: | ---: | ---: |
| drafted test, default | top-1 | 0.045 | 10 of 19 (52.6%) | 6 of 81 (7.4%) |
| drafted test, alternative | mean of top-3 | 0.013 | 9 of 19 (47.4%) | 4 of 81 (4.9%) |
| original, alternative | mean of top-3 | 0.013 | 15 of 15 (100.0%) | 0 of 45 (0.0%) |

Sources: `eval/results/abstain_eval_2026-12-19_before_test.json`, `eval/results/abstain_eval_2026-12-19_test.json`, `eval/results/abstain_eval_2026-12-19_orig.json`.
<!-- abstain-update:end -->

This counts only refusals made before the LLM is called. The LLM can still decline by itself.

## Knowledge lifecycle

Every write follows the same protocol: hash the source, stage the new version in SQLite (invisible to readers), embed only chunks whose text changed, upsert vectors tagged with the version, then flip the readable version in a single SQLite transaction. A failure at any step leaves the previous version fully readable, and `scirag reconcile --repair` finishes the job. Details and the failure table are in [`docs/DESIGN.md`](docs/DESIGN.md#2-versioned-writes-across-two-stores).

Measured by `python -m scirag.eval.run_lifecycle_eval` on a private copy of the 17-document enterprise corpus (`data/enterprise`). Each fault trial checks that readers see a consistent version *while the fault is active*, then that `reconcile` restores a consistent index with the expected end state:

<!-- lifecycle:start -->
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

Source: `eval/results/lifecycle_eval_2026-12-08.json`.
<!-- lifecycle:end -->

The corpus is small, so the wall times mostly show fixed overhead. The chunk counts are the useful part.

## Access control

Documents carry ACLs of principals (`public`, `user:<id>`, `group:<id>`). The caller's principals come from their API key (REST), `SCIRAG_API_KEY` (MCP) or `--user` (CLI). Filtering happens while candidates are generated and again at hydration, so the reranker and the LLM never see text the caller can't read. Unreadable documents are reported as *not found*.

`python -m scirag.eval.run_acl_eval` runs the 34 queries in [`eval/enterprise_queries.jsonl`](eval/enterprise_queries.jsonl) as each of the 6 users in [`data/enterprise/manifest.yaml`](data/enterprise/manifest.yaml), and checks every returned chunk against ACLs recomputed from the manifest file (not read back from the database). The "without filter" column shows what the same queries would have exposed:

<!-- acl:start -->
6 users x 34 queries x 4 modes, top-10. Corpus: 48 documents (17 enterprise). Oracle = ACLs recomputed from the manifest file.

| Mode | Hits checked | Unauthorized (filtered) | Unauthorized without filter | Target recall@10, allowed users (filtered / unfiltered) | Denied target shown (filtered / unfiltered) |
|---|---:|---:|---:|---:|---:|
| dense | 2040 | 0 (0.0%) | 906 (44.4%) | 1.000 / 1.000 | 0 / 98 of 98 |
| sparse | 2040 | 0 (0.0%) | 606 (29.7%) | 1.000 / 1.000 | 0 / 98 of 98 |
| hybrid | 2040 | 0 (0.0%) | 802 (39.3%) | 1.000 / 1.000 | 0 / 98 of 98 |
| hybrid_rerank | 2040 | 0 (0.0%) | 738 (36.2%) | 1.000 / 1.000 | 0 / 98 of 98 |

Reranker inputs checked: 10989, unauthorized: 0. LLM evidence passages checked: 540, unauthorized: 0.

| Permission change on the live index | Before | After | Restored | Passed |
|---|---|---|---|---|
| document ACL revoke (finance loses compensation bands) | True | False | True | True |
| group membership removal (bob leaves hr) | True | False | True | True |

Filtering latency on the 44 arXiv golden questions (ms, p50 / p95, 3 interleaved repeats):

| Mode | unfiltered | public | frank (5 groups) |
|---|---:|---:|---:|
| dense | 40.3 / 50.0 | 61.9 / 80.8 | 63.5 / 83.5 |
| sparse | 18.2 / 31.7 | 19.0 / 27.7 | 20.1 / 27.6 |
| hybrid | 58.9 / 78.7 | 86.1 / 107.0 | 86.9 / 104.3 |

Source: `eval/results/acl_eval_2026-12-08.json`.
<!-- acl:end -->

Where the filtering cost comes from: the embedded Qdrant mode (the default, no server) applies payload filters in Python point by point, which accounts for the dense overhead above. The SQLite re-check costs well under a millisecond. On a Qdrant server with a keyword payload index on `acl` (`scripts/bench_server_filter.py`, same 853 points):

<!-- server-filter:start -->
Dense search p50 / p95, 44 queries x 3, HTTP included: unfiltered: 15.4 / 29.5 ms | public: 15.5 / 26.8 ms | frank (5 groups): 15.5 / 26.1 ms. Filtered results identical to the embedded mode: True. Source: `eval/results/server_filter_2026-12-08.json`.
<!-- server-filter:end -->

These are results on this test corpus and these queries. They show the filter works on this data; they don't prove no input could ever leak.

**Regression check.** The original retrieval benchmark was rerun after the upgrade: once as an anonymous caller (public documents only), and once as a user in all 5 groups with the enterprise documents added as distractors.

<!-- regression:start -->
| Mode | Run | Recall@10 | MRR | nDCG@10 | Same top-10 as original | p50 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense` | original (797 chunks) | 0.489 | 0.315 | 0.317 | | 20 |
| | after upgrade, anonymous caller (797 chunks) | 0.489 | 0.315 | 0.317 | 44/44 | 34 |
| | + 17 enterprise docs, 5-group user (853 chunks) | 0.489 | 0.315 | 0.317 | 44/44 | 51 |
| `sparse` | original (797 chunks) | 0.470 | 0.475 | 0.369 | | 5 |
| | after upgrade, anonymous caller (797 chunks) | 0.470 | 0.475 | 0.369 | 44/44 | 13 |
| | + 17 enterprise docs, 5-group user (853 chunks) | 0.470 | 0.475 | 0.371 | 20/44 | 14 |
| `hybrid` | original (797 chunks) | 0.576 | 0.422 | 0.407 | | 24 |
| | after upgrade, anonymous caller (797 chunks) | 0.576 | 0.422 | 0.407 | 44/44 | 45 |
| | + 17 enterprise docs, 5-group user (853 chunks) | 0.580 | 0.417 | 0.409 | 24/44 | 67 |
| `hybrid_rerank` | original (797 chunks) | 0.667 | 0.609 | 0.523 | | 2542 |
| | after upgrade, anonymous caller (797 chunks) | 0.667 | 0.609 | 0.523 | 44/44 | 2734 |
| | + 17 enterprise docs, 5-group user (853 chunks) | 0.667 | 0.609 | 0.523 | 42/44 | 2895 |

Sources: `eval/results/ablation_2026-11-16.json`, `eval/results/ablation_2026-12-08_post_upgrade.json`, `eval/results/ablation_2026-12-08_acl_full_access_user.json`.
<!-- regression:end -->

Read the quality columns, not the latency column. These runs happened on different days, and the "after upgrade, anonymous" run overlapped with another CPU-heavy job, so their latencies can't be compared. The interleaved measurement in the access-control section above is the controlled comparison. In the third run some top-10 lists differ because the extra documents compete for slots and change BM25's corpus statistics (IDF); the metrics move by at most 0.005.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"
cp .env.example .env                               # add OPENAI_API_KEY (optional: retrieval works without it)

scirag ingest --file data/corpus.txt               # 31 papers, ~3 min on CPU after model download
scirag search "what are reflection tokens" --mode hybrid_rerank
scirag ask "How does Self-RAG decide when to retrieve?"
scirag serve                                       # http://127.0.0.1:8000/docs
scirag mcp                                         # MCP server on stdio
```

Internal documents, users and permissions:

```bash
scirag import data/enterprise --manifest data/enterprise/manifest.yaml   # 17 docs, 6 users (keys printed once)
scirag docs                                        # registry: version, status, knowledge bank
scirag inspect doc:hr/compensation-bands-2026.md   # provenance, hash, ACL, vectors, history
scirag search "L5 salary band" --user alice        # exactly what alice can see
scirag acl revoke doc:hr/compensation-bands-2026.md group:finance
scirag update doc:engineering/database-failover-runbook.md   # skipped if the file is unchanged
scirag reconcile --repair                          # SQLite <-> Qdrant consistency
scirag feedback <query_id> -1 --reason wrong_citation
scirag stats                                       # usage per interface, feedback, lifecycle
```

REST: `X-API-Key: <key>` on `/search`, `/ask`, `/feedback`, `/documents`, `/documents/{id}`, `/documents/{id}/sections`, `/documents/import`, `/documents/{id}/update`, `/documents/{id}/acl`, `DELETE /documents/{id}`, `/admin/consistency`, `/admin/reconcile`, `/admin/stats`, plus `/metrics` (Prometheus) and `/health`.

With Docker. Qdrant runs as a separate service, and the API reads `.env` for the LLM key. The image is ~2.5 GB because of CPU-only torch. Model weights are not baked in: they download on first start into a named volume.

```bash
make demo        # docker compose up, ingest 5 papers via the API, ask one question
```

Without `make` (e.g. Windows):

```bash
docker compose up -d --build
python scripts/demo.py
```

MCP client config:

```json
{"mcpServers": {"scirag": {"command": "scirag", "args": ["mcp"], "env": {"SCIRAG_API_KEY": "<the agent's key>"}}}}
```

Tools: `search_papers`, `ask_paper`, `get_section`, `list_papers`, `inspect_document`, `submit_feedback`, `ingest_paper`, `import_document`, `delete_paper`. Arguments are pydantic models, and their JSON Schema is what `tools/list` returns. The agent sees only what its key's user can read; without a key it is anonymous (public documents only). Write tools are refused unless `security.allow_writes: true`, and only read files from `paths.pdf_dir` / `paths.import_dir`, rejecting path traversal.

## Design decisions

Lifecycle, consistency and access control are covered in [`docs/DESIGN.md`](docs/DESIGN.md). The retrieval and QA decisions:

**Hybrid retrieval.** Dense embeddings handle paraphrase ("when to retrieve" ≈ "on-demand retrieval"). BM25 handles exact tokens such as `IsRel`, `RAG-Token` and dataset names, which small embedding models blur. Neither alone wins on every question type, as the ablation table shows.

**RRF instead of score blending.** Cosine similarity and bm25 live on incomparable scales, and any weighted sum needs tuning per corpus. Reciprocal Rank Fusion (k=60) uses only ranks, has one robust parameter, and lets either side drop out cleanly when it fails. A tuned weighted sum of normalized scores was tested in December 2026 and gave no gain worth keeping on the dev questions.

**Cross-encoder rerank.** The bi-encoder and BM25 are fast but shallow. A cross-encoder reads the query and passage together and re-scores the top 30 fused candidates. The default is `cross-encoder/ms-marco-MiniLM-L-6-v2`: `BAAI/bge-reranker-base` took 21.5 s per query on this CPU against 1.4 s for MiniLM, measured on 30 real candidates. It can still be selected in `config/default.yaml`. Its sigmoid score is also the best signal we have for "is any of this actually relevant?", which drives abstention. (`bge-reranker-base` gave a 0.98 score to a flattened numeric table for "latest NVIDIA stock price"; MiniLM did not.)

**Abstention before generation.** If the top reranker score is below a threshold calibrated on the golden set (`scripts/calibrate_abstain.py`), the system refuses without calling the LLM. The refusal is then deterministic, and the call is never paid for. It does not depend on the LLM choosing to decline. With `gpt-4o-mini` and this prompt the model also declined by itself, so the measured gain here is cost and latency, not accuracy (see the table above). A middle "weak evidence" band still answers but returns `confidence: "low"`. An earlier version told the model in the prompt that the evidence was weak, and that made it refuse answerable questions (see the first-run note above). Leave-one-out numbers are reported next to the in-sample ones, because the thresholds are tuned on the same questions.

**Degradation over failure.** Each dependency has a fallback, and the response's `degraded` field says which one was used. Each fallback has a fault-injection test in `tests/test_fault_injection.py`:

| Failure | Behaviour | `degraded` |
| --- | --- | --- |
| Qdrant down | FTS5 only | `vector_store_unavailable` |
| Embedding model fails to load | FTS5 only | `embedding_unavailable` |
| FTS5 rejects the query | retry with sanitized barewords; if that fails too, dense only | `sparse_query_retried` / `sparse_unavailable` |
| Reranker fails | keep RRF order | `rerank_unavailable` |
| LLM timeout / error (2 retries) | return top passages with citations | `llm_unavailable` |
| Both retrievers return nothing | refuse | `no_results` |
| Embedding/Qdrant fails during an update | keep serving the previous version | `status: pending` + `embedding_unavailable` / `vector_store_unavailable` |
| Old vectors can't be cleaned up | new version served; stale points dropped at hydration | `stale_vectors_pending_cleanup` |
| Qdrant ACL payload can't be updated | SQLite ACL still enforced | `acl_payload_stale` |
| Query log write fails | request still succeeds | counted in `scirag_log_errors_total` |

## How the evaluation works

- `eval/source/qa_set.golden.jsonl` holds 60 questions (45 answerable, 15 unanswerable) about 6 papers. The corpus adds 25 RAG/retrieval papers as distractors (`data/corpus.txt`).
- `python -m scirag.eval.build_golden` re-labels each answerable question. It shows the LLM **all** chunks of the relevant papers, not only the ones our retriever finds, so the labels aren't biased toward our own system. The LLM picks 1–3 quotes (5–15 words) supporting the reference answer. A quote that isn't an exact substring is snapped to the most similar real window of the chunk it names, and kept only at ≥0.85 similarity, so every stored quote is verbatim source text. The output is `eval/golden.jsonl`, and every decision is logged in `eval/results/build_golden.log`.
- `python -m scirag.eval.run_ablation` reports Recall@5/10, MRR and nDCG@10 per mode, with p50/p95 latency measured after a warm-up query. It also reports a paired bootstrap 95% CI (1,000 resamples over questions) for the Recall@10 difference.
- `eval/golden_drafted.jsonl` holds 167 more questions over all 31 papers, split into dev and test before any retrieval run. They are machine-drafted and model-reviewed, not human-reviewed; [`docs/EVAL_SET.md`](docs/EVAL_SET.md) describes how they were made and checked.
- `python -m scirag.eval.compare_runs` compares two runs question by question, with paired bootstrap intervals (10,000 resamples).
- `python scripts/calibrate_abstain.py --write-config` picks the abstention thresholds; `--split dev` and `--evaluate` keep calibration and testing apart.
- `python -m scirag.eval.run_answer_eval` answers every question twice. Configuration A turns abstention and citation checking off; configuration B is the full system. An LLM judge labels each answer sentence as supported, unsupported or no-claim (rules in [`eval/judge_prompt.md`](eval/judge_prompt.md)). Ten random judgments go to [`eval/results/judge_spotcheck.md`](eval/results/judge_spotcheck.md) for manual checking.
- `python -m scirag.eval.run_acl_eval` and `python -m scirag.eval.run_lifecycle_eval` produce the access-control and lifecycle tables (see their sections).
- `python -m scirag.eval.report --readme` regenerates the tables above from `eval/results/*.json`. No number in this README is typed by hand.

**Caveats.**
- The original set is small: 60 questions, written for the original 6 papers. CIs are wide.
- The same 60 questions were used to calibrate the abstention thresholds, to pick the per-paper cap setting, and to fix the weak-evidence behaviour. Treat the results as dev-set numbers, not a held-out test.
- Quotes were picked by `gpt-4o-mini` and snapped to verbatim text automatically. A hand spot-check found most relevant, but some only loosely so. One question (g018) got no valid quote and is left out of the retrieval metrics.
- The judge (`gpt-4o`) comes from the same vendor as the generator (`gpt-4o-mini`).

## Tests

```bash
pytest -q                 # fast suite: hash embedder + lexical reranker fakes, no downloads
pytest -q -m slow         # real bge models
```

## Project layout

```
scirag/
  ingest/      arxiv.py  pdf_parser.py  doc_parsers.py (md/txt/meeting/chat)  pipeline.py (versioned writes)  reconcile.py
  chunk/       section_parser.py  chunker.py  models.py
  storage/     sqlite.py (registry, FTS5, ACLs, users, logs)  qdrant.py
  retrieval/   embedder.py  dense.py  sparse.py  rrf.py  hybrid.py  reranker.py  modes.py
  rag/         llm.py  prompts.py  evidence.py  citations.py  abstention.py  qa.py
  eval/        dataset.py  metrics.py  build_golden.py  run_ablation.py  run_answer_eval.py
               run_acl_eval.py  run_lifecycle_eval.py  report.py
  mcp/         server.py  tools.py
  api/         server.py
  auth.py  service.py  metrics.py  cli.py  config.py  runtime.py
data/enterprise/   simulated internal knowledge base (fictional) + manifest of banks, ACLs, users
docs/DESIGN.md     lifecycle, consistency and access-control design
```

## Future work

- Human review of the drafted questions by more than one annotator, and a larger set of unanswerable ones.
- Better PDF parsing (layout models) for tables, equations and two-column edge cases; appendices whose headings don't say "Appendix" are currently dropped together with the references.
- Query rewriting / multi-hop retrieval for comparison questions that span several papers.
- An async ingest queue, and a streaming `/ask` endpoint.
- Connectors that pull from document and chat systems on a schedule (the lifecycle already handles change detection), and SSO-backed identity in place of static API keys.
- An outbox or per-document checksums so `reconcile` doesn't scan every vector at large scale.

## License

MIT (see `LICENSE`, kept from the earlier, larger project this code was distilled from).
