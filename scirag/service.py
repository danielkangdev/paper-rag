"""Shared service layer used by the CLI, the MCP tools and the FastAPI app.

Every entry point takes the caller's ``Identity`` (``who``) and the ``interface`` it
came from. Authorization lives here and below (retrieval, storage), never in the
interfaces, so the CLI, MCP and REST paths cannot drift apart.

Rules
* Reads are filtered to documents whose ACL matches ``who.principals``. A document
  the caller may not read is reported as *not found* (its existence is not revealed).
* Writes need ``security.allow_writes``; ACL changes, reconcile and stats need an admin.
  An authenticated non-admin cannot write. Anonymous writes are possible only in dev
  mode (``auth.required: false``) and only touch documents anonymous can already read.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from . import metrics, runtime
from .auth import ANONYMOUS, OPERATOR, Forbidden, Identity
from .config import get_settings
from .ingest import pipeline
from .rag import qa
from .retrieval import modes

log = logging.getLogger("scirag.service")

FEEDBACK_REASONS = ("helpful", "incorrect", "wrong_citation", "missing_info", "should_not_abstain",
                    "should_abstain", "other")


class WriteNotAllowed(PermissionError):
    pass


class PathNotAllowed(PermissionError):
    pass


def _require_writes(who: Identity) -> None:
    if who == OPERATOR:  # the local CLI operator; allow_writes guards the remote interfaces
        return
    if not get_settings().security.allow_writes:
        raise WriteNotAllowed("write operations are disabled (set security.allow_writes: true)")
    if not who.is_admin and (not who.anonymous or get_settings().auth.required):
        metrics.inc("scirag_access_denied_total", reason="write_not_admin")
        raise Forbidden("write operations need an admin key")


def _require_admin(who: Identity) -> None:
    if not who.is_admin:
        metrics.inc("scirag_access_denied_total", reason="admin_only")
        raise Forbidden("admin only")


def _visible_doc_or_404(paper_id: str, who: Identity) -> dict:
    store = runtime.sqlite_store()
    doc = store.visible_doc(paper_id, who.principals)
    if doc is None:
        if store.get_doc(paper_id) is not None:
            metrics.inc("scirag_access_denied_total", reason="document_not_visible")
        raise KeyError(f"unknown document: {paper_id}")
    return doc


def _resolve_under(root_setting: str, rel: str, suffixes: set[str] | None) -> Path:
    s = get_settings()
    root = s.resolve(root_setting).resolve()
    candidate = Path(rel)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise PathNotAllowed(f"only files under {root} may be ingested")
    if suffixes and candidate.suffix.lower() not in suffixes:
        raise PathNotAllowed(f"file type not allowed: {candidate.suffix}")
    if not candidate.is_file():
        raise FileNotFoundError(f"no such file: {candidate.name}")
    return candidate


def resolve_pdf(pdf_path: str) -> Path:
    """Resolve ``pdf_path`` inside the configured PDF directory; reject anything outside it."""
    return _resolve_under(get_settings().paths.pdf_dir, pdf_path, {".pdf"})


def _counted(op: str, interface: str, fn, *args, **kwargs):
    t0 = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
    except Exception as exc:
        metrics.inc("scirag_requests_total", interface=interface, op=op, outcome=type(exc).__name__)
        raise
    metrics.inc("scirag_requests_total", interface=interface, op=op, outcome="ok")
    metrics.observe_latency(op, interface, (time.perf_counter() - t0) * 1000)
    if isinstance(out, dict):
        for flag in out.get("degraded") or []:
            metrics.inc("scirag_degraded_total", op=op, flag=flag)
    return out


def _index_metric(res: dict, op: str) -> dict:
    metrics.inc("scirag_index_ops_total", op=op, outcome=res.get("status", "unknown"))
    return res


# ---- writes -------------------------------------------------------------------
def ingest(*, arxiv_id: str | None = None, pdf_path: str | None = None, title: str | None = None,
           force: bool = False, who: Identity = ANONYMOUS, interface: str = "python",
           check_writes: bool = True) -> dict:
    if check_writes:
        _require_writes(who)
    if bool(arxiv_id) == bool(pdf_path):
        raise ValueError("give exactly one of arxiv_id or pdf_path")
    if arxiv_id:
        return _index_metric(_counted("ingest", interface, pipeline.ingest_arxiv, arxiv_id, force=force), "ingest")
    return _index_metric(_counted("ingest", interface, pipeline.ingest_local_pdf, resolve_pdf(pdf_path),
                                  title=title, force=force), "ingest")


def import_document(path: str, *, kb: str, acl: list[str] | None = None, force: bool = False,
                    who: Identity = ANONYMOUS, interface: str = "python", trusted_path: bool = False) -> dict:
    """Import a Markdown / text / meeting / chat / PDF file into knowledge bank ``kb``.

    API and MCP callers may only read from ``paths.import_dir``; the local CLI may pass
    any path (``trusted_path``). Setting an explicit ACL needs an admin.
    """
    _require_writes(who)
    if acl is not None or kb != "public":
        _require_admin(who)
    from .ingest.doc_parsers import SUPPORTED_SUFFIXES

    s = get_settings()
    if trusted_path:
        p, root = Path(path), None
    else:
        p, root = _resolve_under(s.paths.import_dir, path, SUPPORTED_SUFFIXES), s.resolve(s.paths.import_dir)
    return _index_metric(_counted("import", interface, pipeline.import_file, p, kb=kb, acl=acl,
                                  root=root, force=force), "import")


def update_document(paper_id: str, *, force: bool = False, who: Identity = ANONYMOUS,
                    interface: str = "python") -> dict:
    _require_writes(who)
    _visible_doc_or_404(paper_id, who)
    return _index_metric(_counted("update", interface, pipeline.update_document, paper_id, force=force), "update")


def delete_document(paper_id: str, *, who: Identity = ANONYMOUS, interface: str = "python",
                    check_writes: bool = True) -> dict:
    if check_writes:
        _require_writes(who)
    if runtime.sqlite_store().get_doc(paper_id) is None:
        return {"paper_id": paper_id, "deleted": False, "degraded": []}
    _visible_doc_or_404(paper_id, who)
    res = _counted("delete", interface, pipeline.delete_document, paper_id)
    metrics.inc("scirag_index_ops_total", op="delete", outcome=res.get("status", "not_found"))
    return res


def delete_paper(paper_id: str, *, check_writes: bool = True, who: Identity = ANONYMOUS) -> dict:
    return delete_document(paper_id, who=who, check_writes=check_writes)


def change_acl(paper_id: str, *, grant: list[str] = (), revoke: list[str] = (),
               who: Identity = ANONYMOUS, interface: str = "python") -> dict:
    _require_admin(who)
    for p in [*grant, *revoke]:
        if p != "public" and not p.startswith(("user:", "group:")):
            raise ValueError(f"principal must be public, user:<id> or group:<id>: {p!r}")
    return _counted("acl", interface, pipeline.change_acl, paper_id, grant=list(grant), revoke=list(revoke))


def reconcile(*, repair: bool = False, who: Identity = ANONYMOUS, interface: str = "python") -> dict:
    _require_admin(who)
    from .ingest import reconcile as rec

    if repair:
        return _counted("reconcile", interface, rec.repair)
    return _counted("reconcile_check", interface, lambda: rec.public(rec.check()))


# ---- reads ----------------------------------------------------------------------
_DOC_FIELDS = ("paper_id", "title", "year", "n_chunks", "source", "kb", "version", "status")


def list_documents(*, who: Identity = ANONYMOUS) -> list[dict]:
    return [{k: d.get(k) for k in _DOC_FIELDS} for d in runtime.sqlite_store().list_docs(who.principals)]


def list_papers(*, who: Identity = ANONYMOUS) -> list[dict]:
    return list_documents(who=who)


def inspect_document(paper_id: str, *, who: Identity = ANONYMOUS) -> dict:
    """Provenance and index state of one document (ACL and history for admins only)."""
    doc = _visible_doc_or_404(paper_id, who)
    store = runtime.sqlite_store()
    out = {k: doc.get(k) for k in ("paper_id", "title", "authors", "year", "source", "source_url", "kb",
                                   "version", "content_hash", "status", "n_chunks", "created_at",
                                   "updated_at")}
    out["sections"] = len(store.list_sections(paper_id))
    if who.is_admin:
        full = store.get_doc(paper_id)
        out.update({"acl": full["acl"], "pending_version": full["pending_version"],
                    "last_error": full["last_error"], "local_source": full["pdf_path"],
                    "history": store.index_rows(paper_id)[-10:]})
        try:
            from qdrant_client import models

            vs = runtime.vector_store()
            out["vectors"] = vs.client.count(vs.collection, count_filter=models.Filter(must=[
                models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]), exact=True).count
        except Exception as exc:
            out["vectors"] = f"unavailable: {exc}"
    return out


def _log_query(who: Identity, interface: str, kind: str, query: str, res: dict, mode: str | None) -> str | None:
    try:
        hits = res.get("hits") if kind == "search" else res.get("evidence")
        chunk_ids = [h["chunk_id"] for h in hits or []] if kind == "search" else res.get("retrieved", [])
        return runtime.sqlite_store().log_query(
            user_id=who.user_id, interface=interface, kind=kind, query=query, mode=mode,
            latency_ms=res.get("latency_ms"), n_hits=len(chunk_ids),
            abstained=res.get("abstained") if kind == "ask" else None,
            decision=(res.get("decision") or {}).get("decision") if kind == "ask" else None,
            degraded=res.get("degraded", []), chunk_ids=chunk_ids)
    except Exception as exc:  # observability must not break serving
        log.warning("query log write failed: %s", exc)
        metrics.inc("scirag_log_errors_total")
        return None


def search(query: str, mode: str = "hybrid_rerank", top_k: int = 10, *, who: Identity = ANONYMOUS,
           interface: str = "python") -> dict:
    res = _counted("search", interface, lambda: modes.search(query, mode=mode, top_k=top_k,
                                                             principals=who.principals).to_dict())
    res["query_id"] = _log_query(who, interface, "search", query, res, mode)
    return res


def ask(question: str, top_k: int = 10, *, who: Identity = ANONYMOUS, interface: str = "python") -> dict:
    res = _counted("ask", interface, qa.answer, question, top_k=top_k, principals=who.principals)
    res["query_id"] = _log_query(who, interface, "ask", question, res, "hybrid_rerank")
    return res


def get_section(paper_id: str, section: str | int | None = None, *, who: Identity = ANONYMOUS) -> dict:
    _visible_doc_or_404(paper_id, who)
    store = runtime.sqlite_store()
    if section is None or section == "":
        return {"paper_id": paper_id, "sections": store.list_sections(paper_id)}
    row = store.get_section(paper_id, section)
    if row is None:
        raise KeyError(f"section {section!r} not found in {paper_id}")
    return {"paper_id": paper_id, "section": row["name"], "idx": row["idx"],
            "page_start": row["page_start"], "version": row["version"], "text": row["text"]}


def get_passage(chunk_id: str, *, who: Identity = ANONYMOUS) -> dict:
    """One indexed passage and where it came from, if ``who`` may read its document."""
    store = runtime.sqlite_store()
    chunk = store.get_chunks([chunk_id], who.principals).get(chunk_id)
    if chunk is None:
        raise KeyError(f"unknown passage: {chunk_id}")
    doc = _visible_doc_or_404(chunk["paper_id"], who)
    return {**{k: chunk[k] for k in ("chunk_id", "paper_id", "title", "section", "page", "text", "source_url")},
            "local_source": doc["pdf_path"]}


# ---- feedback and usage ------------------------------------------------------------
def submit_feedback(query_id: str, rating: int, *, reason: str | None = None, comment: str | None = None,
                    who: Identity = ANONYMOUS, interface: str = "python") -> dict:
    """Rate a search/ask result. Callers can only rate their own queries."""
    if rating not in (-1, 1):
        raise ValueError("rating must be 1 (good) or -1 (bad)")
    if reason is not None and reason not in FEEDBACK_REASONS:
        raise ValueError(f"reason must be one of {FEEDBACK_REASONS}")
    store = runtime.sqlite_store()
    q = store.get_query(query_id)
    if q is None or q["user_id"] != who.user_id:
        raise KeyError(f"unknown query_id: {query_id}")
    fid = store.add_feedback(query_id=query_id, user_id=who.user_id, interface=interface, rating=rating,
                             reason=reason, comment=(comment or "")[:2000] or None)
    metrics.inc("scirag_feedback_total", rating="positive" if rating > 0 else "negative",
                reason=reason or "unspecified")
    return {"feedback_id": fid, "query_id": query_id, "rating": rating, "reason": reason}


def export_feedback_candidates(out_path: str | Path, *, who: Identity = ANONYMOUS) -> dict:
    """Turn negative feedback into candidate golden-set rows for a human to label.

    Each row has the question, what went wrong and the passages that were retrieved, in
    the golden set's shape with ``answerable``/``evidence`` left for the labeler.
    """
    _require_admin(who)
    store = runtime.sqlite_store()
    rows = store.feedback_rows(negative_only=True)
    seen: set[str] = set()
    out = []
    for f in rows:
        if f["query"] in seen:
            continue
        seen.add(f["query"])
        chunks = store.get_chunks(f["chunk_ids"][:5], None)
        out.append({
            "qid": f"fb-{f['feedback_id']}", "question": f["query"], "answerable": None, "evidence": [],
            "source": "user_feedback", "reason": f["reason"], "comment": f["comment"],
            "system_decision": f["decision"], "abstained": bool(f["abstained"]) if f["abstained"] is not None else None,
            "retrieved": [{"paper_id": c["paper_id"], "section": c["section"], "page": c["page"],
                           "text": c["text"][:300]} for c in (chunks.get(i) for i in f["chunk_ids"][:5]) if c],
        })
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    return {"negative_feedback": len(rows), "candidates": len(out), "path": str(path)}


def stats(*, who: Identity = ANONYMOUS) -> dict:
    _require_admin(who)
    return metrics.usage_stats()


def health() -> dict:
    out: dict = {"status": "ok", "components": {}}
    try:
        out["components"]["sqlite"] = runtime.sqlite_store().counts()
    except Exception as exc:
        out["components"]["sqlite"] = f"error: {exc}"
        out["status"] = "degraded"
    try:
        out["components"]["qdrant"] = {"points": runtime.vector_store().count()}
    except Exception as exc:
        out["components"]["qdrant"] = f"error: {exc}"
        out["status"] = "degraded"
    from .rag.llm import is_configured

    out["components"]["llm_configured"] = is_configured()
    return out
