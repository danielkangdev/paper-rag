"""Knowledge-lifecycle evaluation: incremental indexing cost and recovery from injected faults.

    python -m scirag.eval.run_lifecycle_eval

Runs on a private copy of ``data/enterprise`` in a temporary data directory (embedded
Qdrant, the configured embedding model), so the main index is never touched.

1. Cold import of every document; re-import with no changes; edit one section in 5
   documents and re-import everything; force a full rebuild. Reports wall time and how
   many chunks were embedded vs. reused.
2. Fault injection: 6 fault points x every document. Each trial checks that readers
   never see a half-applied change *while the fault is active* and that
   ``reconcile.repair`` restores a consistent index with the expected end state.

Writes eval/results/lifecycle_eval_<date>.json and .md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

from .. import config, runtime
from ..config import PROJECT_ROOT
from ..ingest import pipeline, reconcile
from ..retrieval.modes import search
from ..storage.qdrant import QdrantStore
from ..storage.sqlite import SqliteStore

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
SOURCE = PROJECT_ROOT / "data" / "enterprise"
READ_MODES = ("dense", "sparse", "hybrid")


def _import_all(root: Path, *, force: bool = False) -> dict:
    t0 = time.perf_counter()
    rs = [pipeline.import_file(p, kb=p.relative_to(root).parts[0], root=root / p.relative_to(root).parts[0],
                               force=force)
          for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in (".md", ".txt", ".json")]
    return {
        "seconds": round(time.perf_counter() - t0, 2),
        "documents": len(rs),
        "indexed": sum(r["status"] == "indexed" for r in rs),
        "skipped": sum(r["status"] == "skipped" for r in rs),
        "embedded": sum(r.get("embedded", 0) for r in rs),
        "reused": sum(r.get("reused", 0) for r in rs),
        "chunks_written": sum(r.get("chunks", 0) for r in rs if r["status"] == "indexed"),
    }


def _append_marker(path: Path, marker: str) -> None:
    """Edit one section: append a sentence to the document's last paragraph / message."""
    if path.suffix == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["type"] == "meeting":
            d["agenda"][-1]["notes"][-1]["text"] += f" Revision note {marker}."
        else:
            d["messages"][-1]["text"] += f" Revision note {marker}."
        path.write_text(json.dumps(d), encoding="utf-8")
    else:
        path.write_text(path.read_text(encoding="utf-8").rstrip() + f" Revision note {marker}.\n", encoding="utf-8")


def _doc_hits(query: str, pid: str, principals=None) -> list:
    return [h for m in READ_MODES for h in search(query, mode=m, top_k=10, principals=principals).hits
            if h.paper_id == pid]


def _fault(kind: str):
    err = RuntimeError(f"injected {kind} failure")
    if kind == "embed":
        return mock.patch.object(runtime.embedder(), "encode_documents", side_effect=err)
    target = {"upsert": (QdrantStore, "upsert"), "crash_before_flip": (SqliteStore, "activate"),
              "cleanup": (QdrantStore, "delete_other_versions"), "delete": (QdrantStore, "delete_paper"),
              "acl_payload": (QdrantStore, "set_acl")}[kind]
    return mock.patch.object(*target, side_effect=err)


FAULTS = ("embed", "upsert", "crash_before_flip", "cleanup", "delete", "acl_payload")


def run_trial(kind: str, path: Path, root: Path, n: int) -> dict:
    store = runtime.sqlite_store()
    kb = path.relative_to(root).parts[0]
    pid = pipeline.doc_id_for(path, root / kb, kb)
    before = store.get_doc(pid)
    marker = f"zq{n:04d}marker"
    during_ok = True
    detail = ""
    with _fault(kind):
        if kind in ("embed", "upsert", "crash_before_flip", "cleanup"):
            _append_marker(path, marker)
            try:
                pipeline.import_file(path, kb=kb, root=root / kb)
            except RuntimeError:
                pass  # the crash case raises out of the write path, as a real crash would
            doc = store.get_doc(pid)
            hits = _doc_hits(marker, pid)
            if kind == "cleanup":  # flipped; stale old points must be ignored
                during_ok = doc["version"] == before["version"] + 1 and all(h.version == doc["version"] for h in hits)
            else:  # not flipped; old version keeps serving and the new text is invisible
                during_ok = (doc["version"] == before["version"]
                             and not any(marker in h.text for h in hits)
                             and all(h.version == before["version"] for h in _doc_hits("the", pid)))
        elif kind == "delete":
            pipeline.delete_document(pid)
            during_ok = not _doc_hits("the", pid) and store.visible_doc(pid, None) is None
        else:  # acl_payload: revoke the bank group; the Qdrant payload update fails
            group = next(p for p in before["acl"] if p.startswith("group:"))
            pipeline.change_acl(pid, revoke=[group])
            during_ok = not _doc_hits("the", pid, frozenset({group}))
    if not during_ok:
        detail = "reader saw inconsistent state during the fault"

    t0 = time.perf_counter()
    rep = reconcile.repair()
    repair_ms = (time.perf_counter() - t0) * 1000
    doc = store.get_doc(pid)
    if kind == "delete":
        end_ok = doc is None and all(p.get("paper_id") != pid for p in runtime.vector_store().scan().values())
    elif kind == "acl_payload":
        end_ok = doc["status"] == "ready"
    else:
        end_ok = (doc["version"] == before["version"] + 1 and doc["status"] == "ready"
                  and any(marker in h.text for h in search(marker, mode="sparse", top_k=5, principals=None).hits))
    end_ok = end_ok and rep["after"]["consistent"]
    if not end_ok:
        detail = (detail + "; " if detail else "") + f"not recovered: {rep['after']}"

    # restore for the next trial
    if kind == "delete":
        pipeline.import_file(path, kb=kb, root=root / kb)
    elif kind == "acl_payload":
        pipeline.change_acl(pid, grant=[group])
    return {"fault": kind, "doc": pid, "during_ok": during_ok, "recovered": end_ok,
            "repair_ms": round(repair_ms, 1), "detail": detail}


def render(res: dict, file: str = "lifecycle_eval_*.json") -> str:
    inc = res["incremental"]
    L = [f"{inc['cold']['documents']} enterprise documents, embedding model `{res['embedding']}`, embedded Qdrant.", "",
         "| Run | Wall time (s) | Indexed | Skipped | Chunks embedded | Vectors reused |", "|---|---:|---:|---:|---:|---:|"]
    for name, label in (("cold", "Cold import"), ("unchanged", "Re-import, nothing changed"),
                        ("edited", "Re-import after editing 5 documents"), ("full_rebuild", "Forced full rebuild")):
        r = inc[name]
        L.append(f"| {label} | {r['seconds']} | {r['indexed']} | {r['skipped']} | {r['embedded']} | {r['reused']} |")
    f = res["faults"]
    L += ["", f"Fault injection: {f['trials']} trials ({len(FAULTS)} fault points x {inc['cold']['documents']} documents).", "",
          "| Fault point | Trials | Readers consistent during fault | Recovered by reconcile | Repair p50 (ms) |",
          "|---|---:|---:|---:|---:|"]
    for kind, r in f["by_fault"].items():
        L.append(f"| {kind} | {r['trials']} | {r['during_ok']} | {r['recovered']} | {r['repair_p50_ms']} |")
    L.append(f"| **all** | {f['trials']} | {f['during_ok']} | {f['recovered']} | |")
    L += ["", f"Source: `eval/results/{file}`."]
    return "\n".join(L)


def write_markdown(res: dict, path: Path) -> Path:
    body = render(res, path.with_suffix(".json").name)
    path.write_text(f"# Lifecycle evaluation ({res['created_at'][:10]})\n\n{body}\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.ERROR)
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temporary data directory")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    tmp = Path(tempfile.mkdtemp(prefix="scirag_lifecycle_"))
    root = tmp / "enterprise"
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("manifest.yaml"))
    s = config.load_settings()
    s.paths.data_dir, s.paths.sqlite_path = str(tmp), str(tmp / "scirag.sqlite")
    s.qdrant.url, s.qdrant.path, s.qdrant.collection = None, str(tmp / "qdrant"), "lifecycle_eval"
    config.set_settings(s)
    try:
        runtime.embedder().encode_documents(["warm up"])  # model load is not indexing time
        inc = {"cold": _import_all(root), "unchanged": _import_all(root)}
        edited = sorted(p for p in root.rglob("*") if p.is_file())[::4][:5]
        for i, p in enumerate(edited):
            _append_marker(p, f"edit{i}")
        inc["edited"] = _import_all(root)
        inc["edited"]["edited_documents"] = [p.relative_to(root).as_posix() for p in edited]
        inc["full_rebuild"] = _import_all(root, force=True)

        trials = []
        files = sorted(p for p in root.rglob("*") if p.is_file())
        n = 0
        for kind in FAULTS:
            for p in files:
                n += 1
                trials.append(run_trial(kind, p, root, n))
            logging.error("fault %s: %d/%d recovered", kind, sum(t["recovered"] for t in trials if t["fault"] == kind),
                          len(files))
        by_fault = {}
        for kind in FAULTS:
            ts = [t for t in trials if t["fault"] == kind]
            ms = sorted(t["repair_ms"] for t in ts)
            by_fault[kind] = {"trials": len(ts), "during_ok": sum(t["during_ok"] for t in ts),
                              "recovered": sum(t["recovered"] for t in ts), "repair_p50_ms": ms[len(ms) // 2]}
        res = {
            "created_at": dt.datetime.now().isoformat(timespec="seconds"),
            "embedding": s.embedding.model_name if s.embedding.provider != "hash" else "hash",
            "incremental": inc,
            "faults": {"trials": len(trials), "during_ok": sum(t["during_ok"] for t in trials),
                       "recovered": sum(t["recovered"] for t in trials), "by_fault": by_fault,
                       "failures": [t for t in trials if not (t["during_ok"] and t["recovered"])]},
            "final_consistency": reconcile.public(reconcile.check()),
        }
    finally:
        config.set_settings(None)
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"lifecycle_eval_{dt.date.today().isoformat()}"
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = write_markdown(res, RESULTS_DIR / f"{stem}.md")
    print(md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
