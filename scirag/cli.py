"""Command-line interface (a trusted local operator: see ``scirag.auth``).

Knowledge
    scirag ingest 2310.11511 2005.11401      # arXiv ids
    scirag ingest --file data/corpus.txt     # one id per line (# comments ok)
    scirag ingest --pdf path/to/paper.pdf    # local PDF
    scirag import data/enterprise/engineering --kb engineering   # .md .txt .json .pdf, file or dir
    scirag import data/enterprise --manifest data/enterprise/manifest.yaml
    scirag docs                              # registry: version, status, kb
    scirag inspect doc:engineering/runbook.md
    scirag update doc:engineering/runbook.md # re-read source; skipped if the hash is unchanged
    scirag delete doc:engineering/runbook.md
    scirag reconcile [--repair]              # SQLite <-> Qdrant consistency

Access control
    scirag users add alice --groups engineering        # prints the API key once
    scirag users list | disable alice
    scirag groups add engineering alice | remove engineering alice
    scirag acl show DOC | grant DOC group:finance | revoke DOC group:finance

Query (as the operator, or --user ID to see exactly what that user can see)
    scirag search "what are reflection tokens" --mode hybrid_rerank [--user alice]
    scirag ask "How does Self-RAG decide when to retrieve?" [--user alice]
    scirag feedback QUERY_ID -1 --reason wrong_citation [--user alice]

Operations
    scirag stats | feedback-export [--out eval/feedback_candidates.jsonl]
    scirag mcp                               # MCP server on stdio
    scirag serve                             # FastAPI on :8000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .retrieval.modes import MODES

IFACE = "cli"


def _read_ids(path: str) -> list[str]:
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    return ids


def _who(args):
    from . import auth

    return auth.identity_for_user(args.user) if getattr(args, "user", None) else auth.OPERATOR


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_ingest(args) -> int:
    from .ingest import pipeline

    if args.pdf:
        _print(pipeline.ingest_local_pdf(args.pdf, title=args.title, force=args.force))
        return 0
    ids = list(args.ids) + (_read_ids(args.file) if args.file else [])
    if not ids:
        print("nothing to ingest", file=sys.stderr)
        return 2
    failed = 0
    for i, aid in enumerate(ids, 1):
        t0 = time.perf_counter()
        try:
            r = pipeline.ingest_arxiv(aid, force=args.force, refresh=args.refresh)
            print(f"[{i}/{len(ids)}] {r['paper_id']}: {r['status']} v{r.get('version')} chunks={r.get('chunks')} "
                  f"degraded={r.get('degraded')} ({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:
            failed += 1
            print(f"[{i}/{len(ids)}] {aid}: FAILED {exc}", file=sys.stderr)
    return 1 if failed else 0


def import_tree(root: Path, *, kb: str | None, manifest: dict | None, force: bool) -> list[dict]:
    """Import a file or a directory. With a manifest, each top-level folder is a
    knowledge bank and its ACL comes from ``banks.<kb>.acl`` (``documents.<path>.acl``
    overrides it for single documents)."""
    from .ingest import pipeline
    from .ingest.doc_parsers import SUPPORTED_SUFFIXES

    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    base = root.parent if root.is_file() else root
    results = []
    for f in files:
        rel = f.relative_to(base).as_posix()
        bank = kb or (rel.split("/", 1)[0] if manifest else "public")
        acl = None
        if manifest:
            spec = (manifest.get("documents") or {}).get(rel) or {}
            acl = spec.get("acl") or (manifest.get("banks") or {}).get(bank, {}).get("acl")
        t0 = time.perf_counter()
        try:
            r = pipeline.import_file(f, kb=bank, acl=acl, root=base / bank if manifest else base, force=force)
        except Exception as exc:
            r = {"paper_id": rel, "status": "error", "error": str(exc)}
        r["seconds"] = round(time.perf_counter() - t0, 2)
        results.append(r)
    return results


def cmd_import(args) -> int:
    import yaml

    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else None
    results = import_tree(Path(args.path), kb=args.kb, manifest=manifest, force=args.force)
    if manifest:
        from . import auth
        from .runtime import sqlite_store

        for uid, spec in (manifest.get("users") or {}).items():
            if sqlite_store().get_user(uid) is None:
                key = auth.create_user(uid, groups=spec.get("groups", []), admin=bool(spec.get("admin")))
                print(f"created user {uid} groups={spec.get('groups', [])} api_key={key}")
    for r in results:
        print(f"{r['paper_id']}: {r['status']} v{r.get('version')} chunks={r.get('chunks')} "
              f"embedded={r.get('embedded')} reused={r.get('reused')} ({r['seconds']}s)"
              + (f" ERROR {r['error']}" if r.get("error") else ""))
    return 1 if any(r["status"] == "error" for r in results) else 0


def cmd_docs(args) -> int:
    from . import service

    for p in service.list_documents(who=_who(args)):
        print(f"{p['paper_id']:<44} v{p['version']:<3} {p['status']:<9} {p['kb']:<12} {p['n_chunks']:>4} chunks  "
              f"{(p['title'] or '')[:60]}")
    return 0


def cmd_inspect(args) -> int:
    from . import service

    _print(service.inspect_document(args.doc_id, who=_who(args)))
    return 0


def cmd_update(args) -> int:
    from . import service

    _print(service.update_document(args.doc_id, force=args.force, who=_who(args), interface=IFACE))
    return 0


def cmd_delete(args) -> int:
    from . import service

    _print(service.delete_document(args.doc_id, who=_who(args), interface=IFACE))
    return 0


def cmd_reconcile(args) -> int:
    from . import service

    res = service.reconcile(repair=args.repair, who=_who(args), interface=IFACE)
    _print(res)
    ok = res["after"]["consistent"] if args.repair else res["consistent"]
    return 0 if ok else 1


def cmd_users(args) -> int:
    from . import auth
    from .runtime import sqlite_store

    if args.action == "add":
        key = auth.create_user(args.user_id, groups=args.groups or [], admin=args.admin)
        print(f"user {args.user_id}: api_key={key}  (shown once; only its hash is stored)")
    elif args.action == "disable":
        print("disabled" if sqlite_store().set_user_disabled(args.user_id, True) else "no such user")
    else:
        for u in sqlite_store().list_users():
            print(f"{u['user_id']:<16} admin={bool(u['is_admin'])} disabled={bool(u['disabled'])} groups={u['groups']}")
    return 0


def cmd_groups(args) -> int:
    from .runtime import sqlite_store

    if args.action == "add":
        sqlite_store().add_member(args.group_id, args.user_id)
    else:
        sqlite_store().remove_member(args.group_id, args.user_id)
    print(f"{args.action} {args.user_id} {'to' if args.action == 'add' else 'from'} group:{args.group_id}")
    return 0


def cmd_acl(args) -> int:
    from . import service
    from .runtime import sqlite_store

    if args.action == "show":
        _print({"paper_id": args.doc_id, "acl": sqlite_store().get_acl(args.doc_id)})
        return 0
    kw = {"grant": [args.principal]} if args.action == "grant" else {"revoke": [args.principal]}
    _print(service.change_acl(args.doc_id, who=_who(args), interface=IFACE, **kw))
    return 0


def cmd_search(args) -> int:
    from . import service

    res = service.search(args.query, mode=args.mode, top_k=args.top_k, who=_who(args), interface=IFACE)
    if args.json:
        _print(res)
        return 0
    print(f"mode={res['mode']} latency={res['latency_ms']}ms degraded={res['degraded']} query_id={res['query_id']}")
    for i, h in enumerate(res["hits"], 1):
        scores = {k: round(v, 4) for k, v in h.items() if k.startswith("score_") and v is not None}
        page = f" p.{h['page']}" if h["page"] else ""
        print(f"{i:>2}. {h['paper_id']} v{h['version']} §{h['section']}{page} {scores}")
        print(f"    {h['text'][:200]}")
    return 0


def cmd_ask(args) -> int:
    from . import service

    res = service.ask(args.question, top_k=args.top_k, who=_who(args), interface=IFACE)
    if args.json:
        _print(res)
        return 0
    print(res["answer"])
    print(f"\n-- decision={res['decision']['decision']} score={res['decision']['score']} "
          f"degraded={res['degraded']} latency={res['latency_ms']}ms query_id={res['query_id']}")
    for c in res["citations"]:
        print(f"   {c['tag']}: {c['label']} ({c['paper_id']} v{c['version']})")
    return 0


def cmd_feedback(args) -> int:
    from . import service

    _print(service.submit_feedback(args.query_id, args.rating, reason=args.reason, comment=args.comment,
                                   who=_who(args), interface=IFACE))
    return 0


def cmd_feedback_export(args) -> int:
    from . import service

    _print(service.export_feedback_candidates(args.out, who=_who(args)))
    return 0


def cmd_stats(args) -> int:
    from . import service

    _print(service.stats(who=_who(args)))
    return 0


def cmd_mcp(_args) -> int:
    from .mcp.server import run_stdio

    return run_stdio()


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("scirag.api.server:app", host=args.host, port=args.port)
    return 0


def cmd_ui(args) -> int:
    try:
        from .ui.app import run
    except ModuleNotFoundError as exc:
        if exc.name != "gradio":
            raise
        print('the browser UI needs Gradio: pip install -e ".[ui]"', file=sys.stderr)
        return 1
    run(args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # avoid UnicodeEncodeError on non-UTF-8 consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="scirag")
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_user(sp):
        sp.add_argument("--user", help="act as this user (default: unrestricted local operator)")
        return sp

    pi = sub.add_parser("ingest", help="ingest arXiv papers or a local PDF")
    pi.add_argument("ids", nargs="*")
    pi.add_argument("--file")
    pi.add_argument("--pdf")
    pi.add_argument("--title")
    pi.add_argument("--force", action="store_true", help="re-index even if unchanged")
    pi.add_argument("--refresh", action="store_true", help="re-hash already indexed papers")
    pi.set_defaults(fn=cmd_ingest)

    pm = sub.add_parser("import", help="import .md/.txt/.json/.pdf files (a file or a directory)")
    pm.add_argument("path")
    pm.add_argument("--kb", help="knowledge bank (default: top-level folder with --manifest, else public)")
    pm.add_argument("--manifest", help="YAML with banks/<kb>/acl, documents/<path>/acl, users")
    pm.add_argument("--force", action="store_true")
    pm.set_defaults(fn=cmd_import)

    with_user(sub.add_parser("docs", help="list documents")).set_defaults(fn=cmd_docs)
    sub.add_parser("papers", help="alias of docs").set_defaults(fn=cmd_docs)
    pn = with_user(sub.add_parser("inspect", help="provenance and index state of a document"))
    pn.add_argument("doc_id")
    pn.set_defaults(fn=cmd_inspect)
    pu = with_user(sub.add_parser("update", help="re-read a document's source"))
    pu.add_argument("doc_id")
    pu.add_argument("--force", action="store_true")
    pu.set_defaults(fn=cmd_update)
    pd = with_user(sub.add_parser("delete", help="delete a document"))
    pd.add_argument("doc_id")
    pd.set_defaults(fn=cmd_delete)
    pr = sub.add_parser("reconcile", help="check (and --repair) SQLite/Qdrant consistency")
    pr.add_argument("--repair", action="store_true")
    pr.set_defaults(fn=cmd_reconcile)

    pus = sub.add_parser("users", help="manage API users")
    pus.add_argument("action", choices=["add", "list", "disable"])
    pus.add_argument("user_id", nargs="?")
    pus.add_argument("--groups", nargs="*")
    pus.add_argument("--admin", action="store_true")
    pus.set_defaults(fn=cmd_users)
    pg = sub.add_parser("groups", help="group membership")
    pg.add_argument("action", choices=["add", "remove"])
    pg.add_argument("group_id")
    pg.add_argument("user_id")
    pg.set_defaults(fn=cmd_groups)
    pa_ = sub.add_parser("acl", help="show/grant/revoke a document's principals")
    pa_.add_argument("action", choices=["show", "grant", "revoke"])
    pa_.add_argument("doc_id")
    pa_.add_argument("principal", nargs="?")
    pa_.set_defaults(fn=cmd_acl)

    ps = with_user(sub.add_parser("search", help="retrieve passages"))
    ps.add_argument("query")
    ps.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    ps.add_argument("--top-k", type=int, default=5)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(fn=cmd_search)

    pa = with_user(sub.add_parser("ask", help="answer a question with citations"))
    pa.add_argument("question")
    pa.add_argument("--top-k", type=int, default=10)
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(fn=cmd_ask)

    pf = with_user(sub.add_parser("feedback", help="rate a search/ask result"))
    pf.add_argument("query_id")
    pf.add_argument("rating", type=int, choices=[1, -1])
    pf.add_argument("--reason")
    pf.add_argument("--comment")
    pf.set_defaults(fn=cmd_feedback)
    pfe = sub.add_parser("feedback-export", help="negative feedback -> candidate eval rows")
    pfe.add_argument("--out", default="eval/feedback_candidates.jsonl")
    pfe.set_defaults(fn=cmd_feedback_export)
    sub.add_parser("stats", help="usage, feedback and index statistics").set_defaults(fn=cmd_stats)

    sub.add_parser("mcp", help="run the MCP server on stdio").set_defaults(fn=cmd_mcp)
    pui = sub.add_parser("ui", help="open the browser UI (this machine only)")
    pui.add_argument("--port", type=int, default=7860)
    pui.set_defaults(fn=cmd_ui)
    pv = sub.add_parser("serve", help="run the FastAPI server")
    pv.add_argument("--host", default="127.0.0.1")
    pv.add_argument("--port", type=int, default=8000)
    pv.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    if args.cmd == "acl" and args.action != "show" and not args.principal:
        p.error("acl grant/revoke needs a principal")
    if args.cmd in ("users",) and args.action in ("add", "disable") and not args.user_id:
        p.error("users add/disable needs a user id")
    try:
        return args.fn(args)
    except (KeyError, PermissionError, FileNotFoundError, ValueError) as exc:
        print(f"error: {str(exc).strip(chr(39))}", file=sys.stderr)
        return 2
