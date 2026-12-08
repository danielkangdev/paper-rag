"""Knowledge lifecycle: index, update, delete, and ACL changes across SQLite and Qdrant.

SQLite and Qdrant cannot share a transaction, so every write follows one protocol
with SQLite's document registry as the source of truth:

1. **Hash.** SHA-256 of the source bytes. Same hash as the readable version -> skip.
2. **Stage.** Write version N+1's sections and chunks to SQLite (``begin_version``).
   They are invisible: readers only see ``chunk.version = paper.version``.
3. **Vectors.** Embed only chunks whose text changed (others reuse their old vector
   from Qdrant), then upsert points tagged with ``version`` and ``acl``.
4. **Flip.** One SQLite transaction sets ``paper.version = N+1`` and drops old rows.
5. **Clean up.** Delete Qdrant points of other versions.

A failure in 2-3 leaves the document on version N (still fully readable) with
``status = failed``; a crash between 3 and 4 leaves ``status = indexing``. A
failure in 5 leaves stale points that readers ignore (hydration re-checks the
version in SQLite). ``reconcile`` finishes or repairs all of these. Every step is
idempotent: chunk ids and point ids are deterministic per (document, version).
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

from .. import runtime
from ..chunk.chunker import build_chunks
from ..chunk.models import Chunk, Paper
from ..chunk.section_parser import split_sections
from ..config import get_settings
from ..storage.sqlite import PUBLIC
from .doc_parsers import ParsedDoc, parse_file, split_markdown

log = logging.getLogger("scirag.ingest")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def embed_with_reuse(chunks: list[Chunk], reuse_from: dict[str, str] | None) -> tuple[list[list[float]], int, int]:
    """Vectors for ``chunks``. ``reuse_from`` maps text_hash -> chunk_id of the previous
    version; those vectors are copied from Qdrant instead of re-embedded.

    Returns (vectors, n_embedded, n_reused).
    """
    reused: dict[str, list[float]] = {}
    if reuse_from:
        wanted = {c.chunk_id: reuse_from[c.text_hash()] for c in chunks if c.text_hash() in reuse_from}
        if wanted:
            try:
                old = runtime.vector_store().get_vectors(sorted(set(wanted.values())))
                reused = {cid: old[oid] for cid, oid in wanted.items() if oid in old}
            except Exception as exc:  # fall back to embedding everything
                log.warning("vector reuse unavailable: %s", exc)
    todo = [c for c in chunks if c.chunk_id not in reused]
    fresh = runtime.embedder().encode_documents([c.embed_text() for c in todo]) if todo else []
    new = dict(zip([c.chunk_id for c in todo], fresh))
    return [reused.get(c.chunk_id) or new[c.chunk_id] for c in chunks], len(todo), len(reused)


def index_document(paper: Paper, parsed: ParsedDoc, *, content_hash: str,
                   acl: list[str] | None = None, force: bool = False) -> dict:
    """Run the versioned write protocol for one document (see module docstring)."""
    s = get_settings()
    store = runtime.sqlite_store()
    t0 = time.perf_counter()
    pid = paper.paper_id
    existing = store.get_doc(pid)
    prev_v = int(existing["version"]) if existing else 0

    if (existing and not force and prev_v > 0 and existing["status"] == "ready"
            and existing["content_hash"] == content_hash):
        ms = (time.perf_counter() - t0) * 1000
        store.log_index(paper_id=pid, op="index", outcome="skipped", from_version=prev_v,
                        to_version=prev_v, duration_ms=ms, detail="content hash unchanged")
        return {"paper_id": pid, "status": "skipped", "reason": "content unchanged",
                "version": prev_v, "chunks": existing["n_chunks"], "degraded": []}

    new_v = max(prev_v, int(existing["pending_version"] or 0) if existing else 0) + 1
    sections, chunks = build_chunks(
        pid, parsed.markdown, title=paper.title, target_tokens=s.chunk.target_tokens,
        overlap_tokens=s.chunk.overlap_tokens, encoding=s.chunk.encoding, version=new_v,
        splitter=split_sections if parsed.paged else split_markdown,
    )
    if not chunks:
        raise ValueError(f"no text extracted from {paper.pdf_path or pid}")
    if not parsed.paged:
        for c in chunks:
            c.page = 0
        for sec in sections:
            sec.page_start = None

    if acl is None and existing is None:
        acl = [PUBLIC]
    store.begin_version(paper, new_v, content_hash, sections, chunks, acl=acl)
    doc_acl = store.get_acl(pid)

    stage = "embedding_unavailable"
    try:
        reuse = None if force or prev_v == 0 else store.text_hash_index(pid, prev_v)
        vectors, n_embedded, n_reused = embed_with_reuse(chunks, reuse)
        stage = "vector_store_unavailable"
        runtime.vector_store().upsert([(c.chunk_id, pid, new_v, doc_acl, v) for c, v in zip(chunks, vectors)])
    except Exception as exc:
        log.warning("indexing %s v%d failed at %s: %s", pid, new_v, stage, exc)
        store.mark_failed(pid, f"{stage}: {exc}")
        store.log_index(paper_id=pid, op="index", outcome="failed", from_version=prev_v, to_version=new_v,
                        duration_ms=(time.perf_counter() - t0) * 1000, n_chunks=len(chunks), detail=stage)
        return {"paper_id": pid, "status": "pending", "version": prev_v, "pending_version": new_v,
                "chunks": len(chunks), "degraded": [stage],
                "message": "previous version still served; run `scirag reconcile` to finish"}

    store.activate(pid, new_v)
    degraded: list[str] = []
    try:
        runtime.vector_store().delete_other_versions(pid, new_v)
    except Exception as exc:  # readers ignore stale points; reconcile removes them
        log.warning("cleanup of old vectors for %s failed: %s", pid, exc)
        degraded.append("stale_vectors_pending_cleanup")
    ms = (time.perf_counter() - t0) * 1000
    store.log_index(paper_id=pid, op="index", outcome="indexed", from_version=prev_v, to_version=new_v,
                    duration_ms=ms, n_chunks=len(chunks), embedded=n_embedded, reused=n_reused)
    return {"paper_id": pid, "status": "indexed", "title": paper.title, "version": new_v,
            "previous_version": prev_v, "sections": len(sections), "chunks": len(chunks),
            "embedded": n_embedded, "reused": n_reused, "content_hash": content_hash,
            "duration_ms": round(ms, 1), "degraded": degraded}


# ---- sources -----------------------------------------------------------------
def ingest_paper(paper: Paper, *, force: bool = False, acl: list[str] | None = None) -> dict:
    """Index a paper whose PDF is at ``paper.pdf_path``."""
    if not paper.pdf_path or not Path(paper.pdf_path).exists():
        raise FileNotFoundError(f"PDF not found for {paper.paper_id}: {paper.pdf_path}")
    store = runtime.sqlite_store()
    digest = sha256_file(paper.pdf_path)
    existing = store.get_doc(paper.paper_id)
    if (existing and not force and existing["version"] > 0 and existing["status"] == "ready"
            and existing["content_hash"] is None):
        # Indexed before content hashes existed: adopt the hash instead of re-embedding.
        store.set_content_hash(paper.paper_id, digest)
    from .pdf_parser import pdf_to_markdown

    parsed = ParsedDoc(title=paper.title, markdown=pdf_to_markdown(paper.pdf_path), source="pdf", paged=True)
    return index_document(paper, parsed, content_hash=digest, acl=acl, force=force)


def ingest_arxiv(identifier: str, *, force: bool = False, refresh: bool = False) -> dict:
    """Index an arXiv paper. Already-indexed ids return without network access unless
    ``refresh`` (re-check the cached PDF's hash) or ``force``."""
    from .arxiv import fetch_arxiv, paper_id_for

    s = get_settings()
    pid = paper_id_for(identifier)
    existing = runtime.sqlite_store().get_doc(pid)
    if existing and existing["version"] > 0 and existing["status"] == "ready" and not (force or refresh):
        return {"paper_id": pid, "status": "skipped", "reason": "already indexed",
                "version": existing["version"], "chunks": existing["n_chunks"], "degraded": []}
    paper = fetch_arxiv(identifier, s.resolve(s.paths.pdf_dir))
    paper.source_url = f"https://arxiv.org/abs/{pid.split(':', 1)[1]}"
    return ingest_paper(paper, force=force)


def ingest_local_pdf(pdf_path: str | Path, *, title: str | None = None, force: bool = False) -> dict:
    """Index a standalone PDF; its id is derived from its bytes (``pdf:<sha1>``)."""
    from .pdf_parser import pdf_title

    path = Path(pdf_path)
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    paper = Paper(paper_id=f"pdf:{digest}", title=title or pdf_title(path) or path.stem, source="pdf",
                  pdf_path=str(path))
    return ingest_paper(paper, force=force)


def doc_id_for(path: Path, root: Path, kb: str) -> str:
    """Stable id for an imported file: its path, so editing the file updates the same document."""
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.name
    return f"doc:{kb}/{rel}"


def import_file(path: str | Path, *, kb: str, acl: list[str] | None = None, root: str | Path | None = None,
                doc_id: str | None = None, source_url: str | None = None, force: bool = False) -> dict:
    """Import one file of any supported format into knowledge bank ``kb``.

    ``acl`` defaults to ``group:<kb>`` (``public`` for the public bank) for new
    documents; an existing document keeps its ACL unless ``acl`` is given.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    parsed = parse_file(path)
    pid = doc_id or doc_id_for(path, Path(root) if root else path.parent, kb)
    existing = runtime.sqlite_store().get_doc(pid)
    if acl is None and existing is None:
        acl = [PUBLIC] if kb == PUBLIC else [f"group:{kb}"]
    paper = Paper(paper_id=pid, title=parsed.title, authors=parsed.authors, year=parsed.year,
                  source=parsed.source, pdf_path=str(path.resolve()), kb=kb,
                  source_url=source_url or parsed.source_url or path.resolve().as_uri())
    return index_document(paper, parsed, content_hash=sha256_file(path), acl=acl, force=force)


def update_document(paper_id: str, *, force: bool = False) -> dict:
    """Re-read a document from its recorded source; a no-op if the content hash is unchanged."""
    doc = runtime.sqlite_store().get_doc(paper_id)
    if doc is None:
        raise KeyError(f"unknown document: {paper_id}")
    src = doc.get("pdf_path")
    if not src or not Path(src).exists():
        raise FileNotFoundError(f"source of {paper_id} is not available: {src}")
    if doc["source"] in ("arxiv", "pdf"):
        paper = Paper(paper_id=paper_id, title=doc["title"], authors=doc["authors"], year=doc["year"],
                      abstract=doc["abstract"], source=doc["source"], pdf_path=src,
                      source_url=doc.get("source_url"), kb=doc.get("kb") or PUBLIC)
        return ingest_paper(paper, force=force)
    return import_file(src, kb=doc["kb"], doc_id=paper_id, source_url=doc.get("source_url"), force=force)


def delete_document(paper_id: str) -> dict:
    """Tombstone in SQLite first (unreadable immediately), then delete vectors, then purge."""
    store = runtime.sqlite_store()
    t0 = time.perf_counter()
    doc = store.get_doc(paper_id)
    if doc is None or not store.mark_deleting(paper_id):
        return {"paper_id": paper_id, "deleted": False, "degraded": []}
    try:
        runtime.vector_store().delete_paper(paper_id)
    except Exception as exc:
        log.warning("qdrant delete failed for %s: %s", paper_id, exc)
        store.log_index(paper_id=paper_id, op="delete", outcome="failed", from_version=doc["version"],
                        duration_ms=(time.perf_counter() - t0) * 1000, detail="vector_store_unavailable")
        return {"paper_id": paper_id, "deleted": True, "status": "deleting",
                "degraded": ["vector_store_unavailable"],
                "message": "unreadable now; run `scirag reconcile` to finish removing vectors"}
    store.purge(paper_id)
    store.log_index(paper_id=paper_id, op="delete", outcome="deleted", from_version=doc["version"],
                    duration_ms=(time.perf_counter() - t0) * 1000)
    return {"paper_id": paper_id, "deleted": True, "status": "purged", "degraded": []}


delete_paper = delete_document  # old name, kept for callers of the first release


def change_acl(paper_id: str, *, grant: list[str] = (), revoke: list[str] = ()) -> dict:
    """Change a document's ACL. SQLite is updated first and is what every read checks,
    so a revoke takes effect immediately even if the Qdrant payload update fails."""
    store = runtime.sqlite_store()
    if store.get_doc(paper_id) is None:
        raise KeyError(f"unknown document: {paper_id}")
    for p in grant:
        store.grant(paper_id, p)
    for p in revoke:
        store.revoke(paper_id, p)
    acl = store.get_acl(paper_id)
    degraded: list[str] = []
    try:
        runtime.vector_store().set_acl(paper_id, acl)
    except Exception as exc:
        log.warning("qdrant ACL payload update failed for %s: %s", paper_id, exc)
        degraded.append("acl_payload_stale")
    store.log_index(paper_id=paper_id, op="acl", outcome="ok" if not degraded else "partial",
                    detail=f"grant={list(grant)} revoke={list(revoke)}")
    return {"paper_id": paper_id, "acl": acl, "degraded": degraded}
