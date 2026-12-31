<div align="center">

<img alt="" src="docs/img/logo.svg" width="72">

# Paper RAG

**Question answering over research papers and internal documents that cites the page, and refuses when it finds no evidence.**

[![ci](https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/danielkangdev/paper-rag/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/danielkangdev/paper-rag)](https://github.com/danielkangdev/paper-rag/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[![Python 3.10 or newer](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![MCP: 9 tools](https://img.shields.io/badge/MCP-9%20tools-6E56CF)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20search-DC244C?logo=qdrant&logoColor=white)
![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5-003B57?logo=sqlite&logoColor=white)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

[Quick start](#quick-start) | [Design](docs/DESIGN.md) | [Experiments](docs/EXPERIMENTS.md) | [Reference](docs/REFERENCE.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cited-dark.svg">
  <img alt="Question: How does Self-RAG decide when to retrieve? Answer: If the probability of generating the Retrieve = Yes token exceeds a designated threshold, retrieval is activated. The citation leads to the marked passage on page 6 of the paper." src="docs/img/cited-light.svg">
</picture>

It runs on your machine with SQLite and Qdrant, and you can use it in the browser, in the terminal, over REST or from an agent through MCP (9 tools).

## In the browser

[![Browser recording: an answer about Self-RAG, and a click on its citation opens the PDF page with the passage marked; a weather question is refused; then alice asks for the L5 salary band and gets no answer, while carol gets it with its source](docs/img/demo.gif)](docs/img/demo.mp4)

*Real answers with the waits cut. The company and its data are fictional. The page shown is from [Self-RAG](https://arxiv.org/abs/2310.11511) (Asai et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with highlighting added.*

## Features

| Feature | What you get |
| --- | --- |
| **Cited&nbsp;answers** | Every citation opens its source with the passage marked, for a PDF on the right page. |
| **Permissions** | People and groups per document, checked inside the search. A forbidden file looks like it does not exist. |
| **Refusals** | Too little evidence means no answer, and the language model is not called. |
| **Hybrid&nbsp;search** | Keyword and vector search together, then a reranker. |
| **Updates** | Unchanged files are skipped, and a new version replaces the old one only when it is complete. |
| **Fallbacks** | If the vector store, the reranker or the language model fails, you still get what the rest can find. |
| **Interfaces** | Browser, terminal, REST API and MCP server for agents. |

## The same question, two people

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/permissions-dark.svg">
  <img alt="Alice in engineering asks for the L5 salary band, gets no answer and is not told that the file exists. Carol in finance gets the answer with its source. In the test, 3,052 of 8,160 search results were not theirs to read with the permission filter off, and 0 with it on." src="docs/img/permissions-light.svg">
</picture>

Permissions are checked during the search and once more before any text is used. Text a person may not read never reaches the reranker, the LLM or the answer.

## What the search finds

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/found-dark.svg">
  <img alt="Share of the evidence in the top ten, on average over 44 questions: keyword search 47.0%, vector search 48.9%, both 57.6%, both with the reranker 66.7%. Median search time: 5, 20, 24 and 2,542 ms." src="docs/img/found-light.svg">
</picture>

Adding keyword search and a reranker finds more of the evidence than vector search alone, at about 2.5 s per query on a laptop CPU. The 44 questions are about 31 papers.

## When it should say no

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/refusals-dark.svg">
  <img alt="Unanswerable questions refused before the language model is called. Far off topic: 13 of 15 by vector similarity, 15 of 15 by the reranker. Close to the topic: 10 of 19 by the reranker." src="docs/img/refusals-light.svg">
</picture>

The limit works on questions that are far off topic, which is also the set it was tuned on. On harder ones, about real methods the papers do not explain, it stops about half, and it also refuses 6 of 81 questions it should answer.

These are small tests. The method, all tables, confidence intervals and what did not work are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## How it works

**Asking a question.**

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

## Documentation

- [Design](docs/DESIGN.md): versions, permissions and the choices behind the search
- [Experiments](docs/EXPERIMENTS.md): every result table, and what did not work
- [Question sets](docs/EVAL_SET.md): where the test questions come from
- [Reference](docs/REFERENCE.md): setup, commands, Docker, the REST API and MCP

## Limits

Paper RAG is a project for learning and measuring. The question sets are small, tables and equations in PDFs are parsed poorly, and users have static API keys instead of single sign-on. What I would do next is in [docs/DESIGN.md](docs/DESIGN.md#7-future-work).

## License

[MIT](LICENSE), kept from the earlier, larger project this code was distilled from.
