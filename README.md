<h1 align="center">Paper RAG</h1>

<p align="center"><b>Question answering over research papers and internal documents that cites the page, and refuses when it finds no evidence.</b></p>

<p align="center">
  <a href="https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/danielkangdev/paper-rag/releases"><img alt="Release" src="https://img.shields.io/github/v/release/danielkangdev/paper-rag"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white">
  <img alt="MCP: 9 tools" src="https://img.shields.io/badge/MCP-9%20tools-6E56CF">
  <img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-vector%20search-DC244C?logo=qdrant&logoColor=white">
  <img alt="SQLite FTS5" src="https://img.shields.io/badge/SQLite-FTS5-003B57?logo=sqlite&logoColor=white">
</p>

<p align="center"><a href="#demo">Demo</a> · <a href="#results">Results</a> · <a href="#how-it-works">How it works</a> · <a href="#quick-start">Quick start</a> · <a href="docs/DESIGN.md">Design</a> · <a href="docs/EXPERIMENTS.md">Experiments</a> · <a href="docs/REFERENCE.md">Reference</a></p>

## Demo

[![Browser recording: an answer about Self-RAG, and a click on its citation opens the PDF page with the passage marked; a weather question is refused; then alice asks for the L5 salary band and gets no answer, while carol gets it with its source](docs/img/demo.gif)](docs/img/demo.mp4)

*Click a citation and the page opens with the passage marked. Then two people ask the same salary question: alice in engineering gets no answer, carol in finance does. Real answers with the waits cut; the company and its data are fictional. The page shown is from [Self-RAG](https://arxiv.org/abs/2310.11511) (Asai et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with highlighting added.*

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
  <img alt="Evidence found in the top ten: keyword search 47.0%, vector search 48.9%, both 57.6%, both with the reranker 66.7%. Median search time: 5, 20, 24 and 2,542 ms. Search results the person may not read, out of 8,160: 3,052 with the filter off, 0 with it on. Unanswerable questions refused: 13 of 15 by vector similarity, 15 of 15 by the reranker, and 10 of 19 on a harder set." src="docs/img/results-light.svg">
</picture>

- **Search.** Adding keyword search and a reranker finds more of the evidence than vector search alone, at about 2.5 s per query on a laptop CPU.
- **Permissions.** 6 users ran 34 queries in 4 search modes, and nothing they may not read came back.
- **Refusals.** The limit works on questions that are far off topic. On harder ones, about real methods the papers do not explain, it stops about half, and it also refuses 6 of 81 questions it should answer. The first set is the one the limit was tuned on.

These are small tests. The method, all tables, confidence intervals and what did not work are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## How it works

**Asking a question.** Yellow marks where permissions are checked. Text a person may not read never reaches the reranker, the LLM or the answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ask-dark.svg">
  <img alt="A question goes to keyword search and vector search, both limited to documents the person may read. The rankings are merged, permissions are checked again in SQLite, and a cross-encoder reranks the top 30. With enough evidence the LLM writes an answer from at most 5 passages and its citations are checked. Without it, the question is refused and the LLM is not called." src="docs/img/ask-light.svg">
</picture>

**Adding a document.** A new version stays invisible until it is complete, so a crash in the middle leaves the old one readable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ingest-dark.svg">
  <img alt="A document whose hash has not changed is skipped. Otherwise it is split by section, chunks whose text changed are embedded, and readers are switched to the new version. Text, permissions and versions are in SQLite, vectors in Qdrant, and scirag reconcile repairs differences between them." src="docs/img/ingest-light.svg">
</picture>

The browser UI, the command line, the REST API and the MCP server share one service layer, so the same rules apply everywhere. The reasons behind these choices are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

You need Python 3.10 or newer. An OpenAI key is optional: without one you get the best passages instead of a written answer. The Python package is called `scirag`.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,ui]"
cp .env.example .env                              # add OPENAI_API_KEY (optional)

scirag ingest --file data/corpus.txt              # 31 papers; downloads the models on first run
scirag import data/enterprise --manifest data/enterprise/manifest.yaml   # 17 fictional documents, 6 users
scirag ui                                         # http://127.0.0.1:7860
```

Or stay in the terminal:

```bash
scirag ask "How does Self-RAG decide when to retrieve?"
scirag search "L5 salary band" --user alice       # exactly what alice can see
```

Docker, the REST API, MCP and all commands are in [docs/REFERENCE.md](docs/REFERENCE.md).

## Limits

Paper RAG is a project for learning and measuring. The question sets are small, tables and equations in PDFs are parsed poorly, and users have static API keys instead of single sign-on. What I would do next is in [docs/DESIGN.md](docs/DESIGN.md#7-future-work).

## License

[MIT](LICENSE), kept from the earlier, larger project this code was distilled from.
