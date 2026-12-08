"""Cross-store consistency check and repair (SQLite registry is the source of truth).

``check()`` compares the readable chunks in SQLite with the points in Qdrant and
reports drift. ``repair()`` fixes it, in this order:

1. documents tombstoned for deletion   -> delete their points, purge SQLite rows
2. documents with an unfinished version -> embed its chunks from SQLite text
   (reusing old vectors where text is unchanged), upsert, flip, clean up
3. readable chunks with no point        -> embed from SQLite text and upsert
4. points no readable chunk owns        -> delete
5. points whose acl/version payload differs from SQLite -> rewrite payload

Every step is idempotent, so running repair twice is safe and the second run is a no-op.
"""

from __future__ import annotations

import logging
import time

from .. import runtime
from ..storage.sqlite import DELETING, FAILED, INDEXING
from .pipeline import embed_with_reuse

log = logging.getLogger("scirag.reconcile")


def check() -> dict:
    store = runtime.sqlite_store()
    docs = store.all_docs()
    acl = {d["paper_id"]: sorted(d["acl"]) for d in docs}
    active = store.active_index()
    pending = store.pending_chunk_ids()
    points = runtime.vector_store().scan()

    missing = sorted(c for c in active if c not in points)
    orphans = sorted(c for c in points if c not in active and c not in pending)
    payload_drift = sorted(
        c for c, (pid, ver) in active.items()
        if c in points and (sorted(points[c].get("acl") or []) != acl.get(pid, [])
                            or points[c].get("version") != ver)
    )
    unfinished = sorted(d["paper_id"] for d in docs if d["status"] in (INDEXING, FAILED, DELETING))
    return {
        "consistent": not (missing or orphans or payload_drift or unfinished),
        "documents": len(docs),
        "readable_chunks": len(active),
        "points": len(points),
        "missing_vectors": len(missing),
        "orphan_vectors": len(orphans),
        "payload_drift": len(payload_drift),
        "unfinished_documents": unfinished,
        "_missing": missing,
        "_orphans": orphans,
        "_drift": payload_drift,
    }


def public(report: dict) -> dict:
    return {k: v for k, v in report.items() if not k.startswith("_")}


def repair() -> dict:
    """Bring Qdrant in line with SQLite and finish interrupted lifecycle operations."""
    t0 = time.perf_counter()
    store = runtime.sqlite_store()
    vs = runtime.vector_store()
    done = {"purged": [], "completed": [], "embedded": 0, "reused": 0,
            "orphans_deleted": 0, "payloads_fixed": 0}

    for d in store.all_docs():
        pid = d["paper_id"]
        if d["status"] == DELETING:
            vs.delete_paper(pid)
            store.purge(pid)
            store.log_index(paper_id=pid, op="reconcile", outcome="purged", from_version=d["version"])
            done["purged"].append(pid)
        elif d["status"] in (INDEXING, FAILED) and d["pending_version"]:
            new_v = int(d["pending_version"])
            chunks = store.chunks_for_version(pid, new_v)
            if not chunks:  # nothing staged: drop this attempt, keep serving the old version
                if d["version"]:
                    store.activate(pid, d["version"])
                else:
                    store.mark_failed(pid, "no staged chunks")
                continue
            # Reuse vectors from the old version, and the staged version's own points if the
            # crash happened after they were written.
            reuse = store.text_hash_index(pid, d["version"]) if d["version"] else {}
            reuse.update({c.text_hash(): c.chunk_id for c in chunks})
            vectors, n_emb, n_reu = embed_with_reuse(chunks, reuse)
            vs.upsert([(c.chunk_id, pid, new_v, d["acl"], v) for c, v in zip(chunks, vectors)])
            prev = store.activate(pid, new_v)
            vs.delete_other_versions(pid, new_v)
            store.log_index(paper_id=pid, op="reconcile", outcome="indexed", from_version=prev,
                            to_version=new_v, n_chunks=len(chunks), embedded=n_emb, reused=n_reu)
            done["completed"].append(pid)
            done["embedded"] += n_emb
            done["reused"] += n_reu

    report = check()
    if report["_missing"]:
        rows = store.get_chunks(report["_missing"], None)
        acl = store.acl_map()
        from ..chunk.models import Chunk

        chunks = [Chunk(**{k: v for k, v in r.items() if k != "source_url"}) for r in rows.values()]
        vectors = runtime.embedder().encode_documents([c.embed_text() for c in chunks])
        vs.upsert([(c.chunk_id, c.paper_id, c.version, acl.get(c.paper_id, []), v)
                   for c, v in zip(chunks, vectors)])
        done["embedded"] += len(chunks)
    if report["_orphans"]:
        vs.delete_chunks(report["_orphans"])
        done["orphans_deleted"] = len(report["_orphans"])
    if report["_drift"]:
        active = store.active_index()
        acl = store.acl_map()
        by_doc: dict[tuple[str, int], list[str]] = {}
        for c in report["_drift"]:
            by_doc.setdefault(active[c], []).append(c)
        for (pid, ver), cids in by_doc.items():
            vs.set_point_payload(cids, {"acl": acl.get(pid, []), "version": ver})
        done["payloads_fixed"] = len(report["_drift"])

    after = public(check())
    return {"repaired": done, "after": after, "duration_ms": round((time.perf_counter() - t0) * 1000, 1)}
