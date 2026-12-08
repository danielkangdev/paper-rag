"""FastAPI app over the shared service layer (same rules as the CLI and MCP tools).

Identity comes only from the ``X-API-Key`` header; no request body has a user field.
Errors: 401 bad/missing key, 403 not allowed, 404 unknown *or unreadable* document,
503 identity store unavailable (fail closed).
"""

from __future__ import annotations

from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__, auth, metrics, service
from ..config import get_settings

app = FastAPI(title="scirag", version=__version__,
              description="Permission-aware hybrid-retrieval RAG with versioned indexing and grounded citations.")
IFACE = "api"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # e.g. a smuggled "user_id" is a 422, not ignored


class IngestRequest(_Strict):
    arxiv_id: str | None = None
    pdf_path: str | None = Field(None, description="Relative to the configured PDF directory")
    title: str | None = None
    force: bool = False


class ImportRequest(_Strict):
    path: str = Field(..., description="Relative to the configured import directory")
    kb: str = "public"
    acl: list[str] | None = None
    force: bool = False


class SearchRequest(_Strict):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(10, ge=1, le=50)


class AskRequest(_Strict):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(10, ge=1, le=50)


class FeedbackRequest(_Strict):
    query_id: str
    rating: Literal[1, -1]
    reason: Literal[service.FEEDBACK_REASONS] | None = None  # type: ignore[valid-type]
    comment: str | None = Field(None, max_length=2000)


class AclRequest(_Strict):
    grant: list[str] = []
    revoke: list[str] = []


def identity(x_api_key: str | None = Header(default=None)) -> auth.Identity:
    try:
        return auth.identity_for_key(x_api_key, required=get_settings().auth.required)
    except auth.AuthError as exc:
        metrics.inc("scirag_access_denied_total", reason="unauthenticated")
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except auth.AuthUnavailable as exc:
        metrics.inc("scirag_access_denied_total", reason="auth_unavailable")
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (service.WriteNotAllowed, service.PathNotAllowed, auth.Forbidden) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return service.health()


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus() -> str:
    return metrics.prometheus_text()


@app.post("/ingest")
def ingest(req: IngestRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.ingest, arxiv_id=req.arxiv_id, pdf_path=req.pdf_path, title=req.title,
                 force=req.force, who=who, interface=IFACE)


@app.post("/documents/import")
def import_document(req: ImportRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.import_document, req.path, kb=req.kb, acl=req.acl, force=req.force, who=who,
                 interface=IFACE)


@app.post("/search")
def search(req: SearchRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.search, req.query, mode=req.mode, top_k=req.top_k, who=who, interface=IFACE)


@app.post("/ask")
def ask(req: AskRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.ask, req.question, top_k=req.top_k, who=who, interface=IFACE)


@app.post("/feedback")
def feedback(req: FeedbackRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.submit_feedback, req.query_id, req.rating, reason=req.reason, comment=req.comment,
                 who=who, interface=IFACE)


@app.get("/papers")
def papers(who: auth.Identity = Depends(identity)) -> dict:
    return {"papers": service.list_documents(who=who)}


@app.get("/documents")
def documents(who: auth.Identity = Depends(identity)) -> dict:
    return {"documents": service.list_documents(who=who)}


@app.get("/documents/{paper_id:path}/sections")
def sections(paper_id: str, section: str | None = None, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.get_section, paper_id, section, who=who)


@app.post("/documents/{paper_id:path}/update")
def update(paper_id: str, force: bool = False, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.update_document, paper_id, force=force, who=who, interface=IFACE)


@app.post("/documents/{paper_id:path}/acl")
def acl(paper_id: str, req: AclRequest, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.change_acl, paper_id, grant=req.grant, revoke=req.revoke, who=who, interface=IFACE)


@app.get("/documents/{paper_id:path}")
def inspect(paper_id: str, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.inspect_document, paper_id, who=who)


@app.delete("/documents/{paper_id:path}")
def delete(paper_id: str, who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.delete_document, paper_id, who=who, interface=IFACE)


@app.get("/admin/consistency")
def consistency(who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.reconcile, repair=False, who=who, interface=IFACE)


@app.post("/admin/reconcile")
def reconcile(who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.reconcile, repair=True, who=who, interface=IFACE)


@app.get("/admin/stats")
def stats(who: auth.Identity = Depends(identity)) -> dict:
    return _call(service.stats, who=who)
