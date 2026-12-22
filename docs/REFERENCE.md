# Reference

Setup, commands, the REST API, MCP and tests.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,ui,dev]"
cp .env.example .env                               # add OPENAI_API_KEY (optional: retrieval works without it)

scirag ingest --file data/corpus.txt               # 31 papers; downloads the models on first run
scirag search "what are reflection tokens" --mode hybrid_rerank
scirag ask "How does Self-RAG decide when to retrieve?"
scirag ui                                          # browser UI at http://127.0.0.1:7860
scirag serve                                       # http://127.0.0.1:8000/docs
scirag mcp                                         # MCP server on stdio
```

## Documents, users and permissions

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

## Browser UI

`scirag ui` needs the `ui` extra ([Gradio](https://github.com/gradio-app/gradio), Apache-2.0). Ask a question or search, click a citation to see the cited PDF page with the passage marked, and switch the person asking to see what changes. Imported Markdown, text and chat files show the passage itself.

It lists the local users and can ask as any of them without a key, as `scirag ask --user` does. So it only listens on 127.0.0.1, and there is no option to change that. Every question and every click goes through the same permission checks as the API. Embedded Qdrant allows one process at a time, so stop the UI before running other commands, or point both at a Qdrant server.

## REST API

`X-API-Key: <key>` on `/search`, `/ask`, `/feedback`, `/documents`, `/documents/{id}`, `/documents/{id}/sections`, `/documents/import`, `/documents/{id}/update`, `/documents/{id}/acl`, `DELETE /documents/{id}`, `/admin/consistency`, `/admin/reconcile`, `/admin/stats`, plus `/metrics` (Prometheus) and `/health`.

## Docker

Qdrant runs as a separate service, and the API reads `.env` for the LLM key. The image is large because it includes CPU-only torch. Model weights are not baked in: they download on first start into a named volume.

```bash
make demo        # docker compose up, ingest 5 papers via the API, ask one question
```

Without `make` (e.g. Windows):

```bash
docker compose up -d --build
python scripts/demo.py
```

## MCP

Client config:

```json
{"mcpServers": {"scirag": {"command": "scirag", "args": ["mcp"], "env": {"SCIRAG_API_KEY": "<the agent's key>"}}}}
```

Tools: `search_papers`, `ask_paper`, `get_section`, `list_papers`, `inspect_document`, `submit_feedback`, `ingest_paper`, `import_document`, `delete_paper`. Arguments are pydantic models, and their JSON Schema is what `tools/list` returns. The agent sees only what its key's user can read; without a key it is anonymous (public documents only). Write tools are refused unless `security.allow_writes: true`, and only read files from `paths.pdf_dir` / `paths.import_dir`, rejecting path traversal.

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
               run_acl_eval.py  run_lifecycle_eval.py  report.py  figures.py
  mcp/         server.py  tools.py
  api/         server.py
  ui/          app.py (Gradio)  views.py (answers, sources, page viewer)
  auth.py  service.py  metrics.py  cli.py  config.py  runtime.py
data/enterprise/   simulated internal knowledge base (fictional) + manifest of banks, ACLs, users
docs/DESIGN.md     lifecycle, consistency and access-control design
```
