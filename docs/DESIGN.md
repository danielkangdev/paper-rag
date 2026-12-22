# Design notes: knowledge lifecycle and access control

This document covers the parts added on top of the retrieval/QA core: how documents
are versioned and kept consistent across two stores, how access control is enforced,
and how feedback and usage are captured. Measured results are in [EXPERIMENTS.md](EXPERIMENTS.md); every
number there comes from `eval/results/*.json`.

## 1. Data model

SQLite is the **source of truth**. Qdrant is a derived index that can be rebuilt from
SQLite alone (`scirag reconcile --repair` re-embeds from the stored chunk text).

| Table | Role |
| --- | --- |
| `paper` | Document registry. Provenance (`source`, `source_url`, local source path, `kb`), `content_hash` (SHA-256 of the source bytes), readable `version`, lifecycle `status`, `pending_version`, `last_error`. Kept under its original name; it holds every format, not only papers. |
| `section`, `chunk` | Rows carry `version`. `chunk.text_hash` is the hash of the exact text that gets embedded. |
| `chunk_fts` | FTS5 over chunks, kept in sync by triggers. |
| `doc_acl` | `(paper_id, principal)`; principals are `public`, `user:<id>`, `group:<id>`. |
| `app_user`, `group_member` | API users (only `sha256(api_key)` is stored) and group membership. |
| `query_log`, `feedback`, `index_log` | Every search/ask, every rating, every lifecycle operation. |

Qdrant point payload: `chunk_id`, `paper_id`, `version`, `acl`.

Provenance returned with every hit and citation: document id, title, section, page
(PDFs only), version, `source_url`. `scirag inspect <id>` adds the content hash,
status, ACL, vector count and the last lifecycle events.

## 2. Versioned writes across two stores

SQLite and Qdrant cannot share a transaction. Instead of trying to make the two writes
atomic, the design makes the *switch* atomic, and only in SQLite:

```
hash ─► same as readable version? ─► skip (no parsing, no embedding)
  │
  ▼
stage v(N+1) rows in SQLite         readers: chunk.version = paper.version  → still v(N)
  │
  ▼
embed changed chunks only,           unchanged text (same text_hash) copies its old vector
upsert points {version: N+1, acl}
  │
  ▼
FLIP: one SQLite transaction         paper.version = N+1, delete v(N) rows
  │
  ▼
delete Qdrant points of other versions (best effort)
```

The **visibility rule** is applied inside every read query (FTS5 MATCH, hydration of
dense hits, sections, listings): a chunk is readable iff
`chunk.version = paper.version AND paper.version > 0 AND <ACL matches>`.

What each failure leaves behind, and why readers are unaffected:

| Failure point | State | What readers see | Repair |
| --- | --- | --- | --- |
| Embedding or Qdrant upsert | `status=failed`, `pending_version=N+1`, staged rows | v(N), complete in both stores | embed staged chunks from SQLite, upsert, flip |
| Crash after upsert, before flip | `status=indexing`, v(N+1) points exist | v(N): dense may *return* v(N+1) points, but hydration drops them (version check in SQLite) | reuse the existing v(N+1) vectors, flip |
| Old-point cleanup | flipped, stale v(N) points | v(N+1): stale points are dropped at hydration | delete orphan points |
| Delete with Qdrant down | tombstone `version=0, status=deleting` | nothing (unreadable immediately) | delete points, purge rows |
| ACL payload update | SQLite ACL changed, Qdrant payload stale | SQLite re-check wins: a stale payload can *hide* a document, never *leak* one | rewrite payloads |
| Qdrant volume lost | readable chunks with no point | sparse results only for those chunks | re-embed from SQLite text |

Every step is idempotent: chunk ids and Qdrant point ids are deterministic per
(document, section, ordinal, version), staging deletes leftovers of the same version
first, and running `repair` twice makes the second run a no-op (tested).

`reconcile.check()` compares readable chunks in SQLite with the points in Qdrant and
reports missing vectors, orphan vectors, payload drift and unfinished documents.

### Trade-offs

* **Consistency over availability for new content.** In the first release a Qdrant
  failure still published the document (sparse-only). Now a failed update keeps
  serving the previous version and a failed *new* document stays invisible until
  repair. For a knowledge base that agents act on, a mix of versions is worse than
  slightly stale content.
* **Hydration is the authority.** Qdrant filters by ACL during the ANN search so
  unauthorized points do not consume the top-k, but the final word is SQLite. This
  costs one indexed lookup per candidate and removes a whole class of
  cache-inconsistency leaks.
* **Stale points can still take top-k slots** in the window between a crash and
  repair (dense recall can dip for that document). Readers never see wrong content;
  they may see less of it until `reconcile` runs.
* **Vector reuse assumes the same embedding model.** Changing the model needs
  `--force` (full rebuild, no reuse).
* **`reconcile` scans every point.** Fine at this scale (~900 points); a large
  deployment would keep a per-document checksum or an outbox table instead.

## 3. Access control

**Authentication** (who is calling) and **authorization** (what they may read) are
separate.

* API: identity comes only from the `X-API-Key` header. Request models forbid extra
  fields, so a body with `"user_id": "bob"` is rejected (422) rather than ignored.
* MCP over stdio: the key is read from `SCIRAG_API_KEY` in the server's environment,
  set by whoever launches the server for an agent.
* CLI: a trusted local operator (like a database shell). `--user <id>` runs a query
  with exactly that user's permissions, which is how ACLs are debugged.
* `auth.required: false` (dev/demo): requests without a key are anonymous and get
  `{public}`. `true`: a key is required. An invalid key is always 401.
* If the user store cannot be read, the request fails with 503. It never falls back
  to anonymous or to a broader principal set (**fail closed**). An empty principal
  set matches nothing.

**Authorization** is by principals. A document is readable iff its ACL shares at
least one principal with the caller's set `{public, user:<id>, group:<g>...}`, which
is recomputed from SQLite on every request, so group removal applies to the next
query without any cache invalidation.

Where it is enforced:

1. **Candidate generation.** Qdrant `MatchAny` filter on the `acl` payload; FTS5 query
   joined to `doc_acl`. Unauthorized chunks never enter RRF.
2. **Hydration.** SQLite re-applies version + ACL to every candidate id.
3. Therefore the reranker, the LLM prompt and the response only ever contain readable
   chunks. Nothing is filtered *after* generation.
4. **Direct access** (`get_section`, `inspect`, `/documents/{id}`, MCP `get_section`):
   an unreadable document is reported as *not found*, not *forbidden*, so callers
   cannot probe which documents exist.
5. **Writes** need `security.allow_writes`; an authenticated non-admin cannot write;
   ACL changes, reconcile, stats and feedback export need an admin.

Knowledge banks (`kb`) are labels plus a *default* ACL for imports
(`group:<kb>`). Per-document overrides (for example, compensation bands readable by HR
and Finance) live in the same `doc_acl` table.

### Not covered

* No row-level security inside a document (a document is readable or not).
* No SSO/OAuth; API keys are static until rotated (`scirag users add <id>` rotates).
* Feedback, query logs and the operator CLI are not access-filtered for admins.
* The leakage evaluation proves zero unauthorized results *on the test corpus and
  queries*; it is a regression test, not a proof for arbitrary inputs.

## 4. Feedback and observability

* Every `search` and `ask` returns a `query_id` and is logged with user, interface
  (api / mcp / cli), latency, abstention decision, degradation flags and retrieved
  chunk ids. A failure to write the log is counted and never fails the request.
* `POST /feedback` / MCP `submit_feedback` / `scirag feedback` record a rating (+1/-1)
  and a reason (`incorrect`, `wrong_citation`, `missing_info`, `should_not_abstain`,
  ...). Users can only rate their own queries.
* `scirag feedback-export` turns negative feedback into candidate golden-set rows
  (question, reason, retrieved passages, `answerable`/`evidence` left blank for a
  human labeler), so production failures become regression tests.
* `scirag stats` / `GET /admin/stats`: queries per interface (adoption), abstention
  rate, degraded rate, p50/p95 latency, feedback ratio and reasons, lifecycle
  outcomes, embeddings computed vs. reused.
* `GET /metrics`: Prometheus text format: request counts and latency histograms by
  interface/operation, access denials by reason, degradation flags, lifecycle
  outcomes, documents by status.

## 5. Formats

PDF (academic section heuristics, page numbers), Markdown (front matter for
`source_url`/`title`; `#` headings are sections), plain text (ALL-CAPS lines are
headings), meeting notes JSON (one section per agenda topic plus attendees and action
items), chat JSON (one section per channel-day). All formats share one chunker and one
data model; non-PDF citations omit the page: `[Title, §Section]`.

## 6. Retrieval and QA decisions

**Hybrid retrieval.** Dense embeddings handle paraphrase ("when to retrieve" ≈ "on-demand retrieval"). BM25 handles exact tokens such as `IsRel`, `RAG-Token` and dataset names, which small embedding models blur. Neither alone wins on every question type, as the [ablation table](EXPERIMENTS.md#retrieval-ablation) shows.

**RRF instead of score blending.** Cosine similarity and bm25 live on incomparable scales, and any weighted sum needs tuning per corpus. Reciprocal Rank Fusion (k=60) uses only ranks, has one robust parameter, and lets either side drop out cleanly when it fails. A tuned weighted sum of normalized scores was tested in December 2026 and gave no gain worth keeping on the dev questions.

**Cross-encoder rerank.** The bi-encoder and BM25 are fast but shallow. A cross-encoder reads the query and passage together and re-scores the top 30 fused candidates. The default is `cross-encoder/ms-marco-MiniLM-L-6-v2`: `BAAI/bge-reranker-base` was clearly slower on this laptop's CPU, so MiniLM was chosen. The larger model can still be selected in `config/default.yaml`. MiniLM's sigmoid score is also the best signal we have for "is any of this actually relevant?", which drives abstention. (`bge-reranker-base` gave a high score to a flattened numeric table for "latest NVIDIA stock price"; MiniLM did not.)

**Abstention before generation.** If the top reranker score is below a threshold calibrated on the golden set (`scripts/calibrate_abstain.py`), the system refuses without calling the LLM. The refusal is then deterministic, and the call is never paid for. It does not depend on the LLM choosing to decline. With `gpt-4o-mini` and this prompt the model also declined by itself, so the measured gain here is cost and latency, not accuracy (see [the comparison](EXPERIMENTS.md#answer-quality-baseline-vs-full-system)). A middle "weak evidence" band still answers but returns `confidence: "low"`. An earlier version told the model in the prompt that the evidence was weak, and that made it refuse answerable questions (see [the first-run note](EXPERIMENTS.md#answer-quality-baseline-vs-full-system)). Leave-one-out numbers are reported next to the in-sample ones, because the thresholds are tuned on the same questions.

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

## 7. Future work

- Human review of the drafted questions by more than one annotator, and a larger set of unanswerable ones.
- Better PDF parsing (layout models) for tables, equations and two-column edge cases; appendices whose headings don't say "Appendix" are currently dropped together with the references.
- Query rewriting / multi-hop retrieval for comparison questions that span several papers.
- An async ingest queue, and a streaming `/ask` endpoint.
- Connectors that pull from document and chat systems on a schedule (the lifecycle already handles change detection), and SSO-backed identity in place of static API keys.
- An outbox or per-document checksums so `reconcile` doesn't scan every vector at large scale.
