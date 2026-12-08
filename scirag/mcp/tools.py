"""The nine MCP tools. Arguments are pydantic models; their JSON Schema is what
``tools/list`` advertises, and every call is validated against it.

Identity: the server resolves ``SCIRAG_API_KEY`` from its environment on every call,
so an agent sees exactly what that key's user may read. No key means anonymous
(public documents only), or an error when ``auth.required`` is true.

Writes (``ingest_paper``, ``import_document``, ``delete_paper``) are refused unless
``security.allow_writes`` is true. ``ingest_paper`` only reads PDFs from the PDF
directory and ``import_document`` only reads from ``paths.import_dir``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from .. import auth, service
from ..config import get_settings

IFACE = "mcp"


def current_identity() -> auth.Identity:
    return auth.identity_for_key(os.environ.get("SCIRAG_API_KEY"), required=get_settings().auth.required)


class IngestPaperArgs(BaseModel):
    arxiv_id: str | None = Field(None, description="arXiv id, e.g. 2310.11511")
    pdf_path: str | None = Field(None, description="PDF path relative to the configured PDF directory")
    title: str | None = Field(None, description="Optional title for a local PDF")
    force: bool = Field(False, description="Re-ingest even if already indexed")

    @model_validator(mode="after")
    def _one_source(self):
        if bool(self.arxiv_id) == bool(self.pdf_path):
            raise ValueError("give exactly one of arxiv_id or pdf_path")
        return self


class ListPapersArgs(BaseModel):
    pass


class SearchPapersArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=50)


class AskPaperArgs(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(10, ge=1, le=50)


class GetSectionArgs(BaseModel):
    paper_id: str = Field(..., description="e.g. arxiv:2310.11511")
    section: str | None = Field(None, description="Section name or index; omit to list sections")


class DeletePaperArgs(BaseModel):
    paper_id: str


class ImportDocumentArgs(BaseModel):
    path: str = Field(..., description="File under the import directory (.md .txt .json .pdf)")
    kb: str = Field("public", description="Knowledge bank; non-public banks need an admin key")
    force: bool = Field(False, description="Re-index even if the content hash is unchanged")


class InspectDocumentArgs(BaseModel):
    paper_id: str = Field(..., description="Document id, e.g. arxiv:2310.11511 or doc:engineering/runbook.md")


class SubmitFeedbackArgs(BaseModel):
    query_id: str = Field(..., description="query_id returned by search_papers or ask_paper")
    rating: Literal[1, -1]
    reason: Literal[service.FEEDBACK_REASONS] | None = None  # type: ignore[valid-type]
    comment: str | None = Field(None, max_length=2000)


def _search(a: SearchPapersArgs, who: auth.Identity) -> dict:
    res = service.search(a.query, mode=a.mode, top_k=a.top_k, who=who, interface=IFACE)
    for h in res["hits"]:
        h["text"] = h["text"][:800]
    return res


Handler = Callable[[BaseModel, auth.Identity], object]
TOOLS: dict[str, tuple[type[BaseModel], str, Handler]] = {
    "ingest_paper": (IngestPaperArgs, "Ingest a paper by arXiv id or a PDF from the PDF directory (requires allow_writes).",
                     lambda a, w: service.ingest(arxiv_id=a.arxiv_id, pdf_path=a.pdf_path, title=a.title,
                                                 force=a.force, who=w, interface=IFACE)),
    "list_papers": (ListPapersArgs, "List the documents you can read.",
                    lambda a, w: {"papers": service.list_documents(who=w)}),
    "search_papers": (SearchPapersArgs, "Retrieve passages with dense / sparse / hybrid / hybrid_rerank.", _search),
    "ask_paper": (AskPaperArgs, "Answer a question with citations [Title, §Section, p.N], or abstain.",
                  lambda a, w: service.ask(a.question, top_k=a.top_k, who=w, interface=IFACE)),
    "get_section": (GetSectionArgs, "Get the full text of one section, or list a document's sections.",
                    lambda a, w: service.get_section(a.paper_id, a.section, who=w)),
    "delete_paper": (DeletePaperArgs, "Delete a document and its chunks/vectors (requires allow_writes).",
                     lambda a, w: service.delete_document(a.paper_id, who=w, interface=IFACE)),
    "import_document": (ImportDocumentArgs, "Import a Markdown/text/meeting/chat/PDF file from the import directory (requires allow_writes).",
                        lambda a, w: service.import_document(a.path, kb=a.kb, force=a.force, who=w, interface=IFACE)),
    "inspect_document": (InspectDocumentArgs, "Provenance of a document: source, version, content hash, index status.",
                         lambda a, w: service.inspect_document(a.paper_id, who=w)),
    "submit_feedback": (SubmitFeedbackArgs, "Rate an answer or search result (1 good / -1 bad) with an optional reason.",
                        lambda a, w: service.submit_feedback(a.query_id, a.rating, reason=a.reason,
                                                             comment=a.comment, who=w, interface=IFACE)),
}


def list_tools() -> list[dict]:
    out = []
    for name, (model, desc, _) in TOOLS.items():
        schema = model.model_json_schema()
        schema.pop("title", None)
        out.append({"name": name, "description": desc, "inputSchema": schema})
    return out


def _content(payload: object, *, is_error: bool = False) -> dict:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": text}], "structuredContent": payload if isinstance(payload, dict) else {"result": payload}, "isError": is_error}


def call_tool(name: str, arguments: dict | None) -> dict:
    if name not in TOOLS:
        return _content({"error": "unknown_tool", "message": f"unknown tool: {name}"}, is_error=True)
    model, _, fn = TOOLS[name]
    try:
        args = model.model_validate(arguments or {})
    except ValidationError as exc:
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return _content({"error": "invalid_arguments", "details": errors}, is_error=True)
    try:
        who = current_identity()
    except auth.AuthError as exc:
        return _content({"error": "unauthenticated", "message": str(exc)}, is_error=True)
    except auth.AuthUnavailable as exc:
        return _content({"error": "auth_unavailable", "message": str(exc)}, is_error=True)
    try:
        return _content(fn(args, who))
    except auth.Forbidden as exc:
        return _content({"error": "forbidden", "message": str(exc)}, is_error=True)
    except service.WriteNotAllowed as exc:
        return _content({"error": "writes_disabled", "message": str(exc)}, is_error=True)
    except service.PathNotAllowed as exc:
        return _content({"error": "path_not_allowed", "message": str(exc)}, is_error=True)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        return _content({"error": "not_found_or_invalid", "message": str(exc).strip("'\"")}, is_error=True)
    except Exception as exc:  # never crash the server loop
        return _content({"error": "internal", "message": str(exc).splitlines()[0][:300]}, is_error=True)
