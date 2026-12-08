"""ACL-filter latency on a Qdrant *server* with a payload index (vs. the embedded local mode).

    docker compose up -d qdrant
    python scripts/bench_server_filter.py [--url http://localhost:6333]

Copies the current index's points into a temporary collection on the server, creates a
keyword payload index on ``acl``, times dense search on the 44 golden questions with
no filter / public / a 5-group user, checks the filtered results equal the embedded
mode's, then drops the collection. Writes eval/results/server_filter_<date>.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import time

from qdrant_client import QdrantClient, models

from scirag import runtime
from scirag.auth import identity_for_user
from scirag.config import PROJECT_ROOT
from scirag.eval.dataset import GOLDEN_PATH, load_golden
from scirag.storage.qdrant import point_id

COLLECTION = "acl_latency_bench"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--user", default="frank")
    args = ap.parse_args()
    srv = QdrantClient(url=args.url)
    local = runtime.vector_store()
    pts, off = [], None
    while True:
        batch, off = local.client.scroll(local.collection, limit=1024, offset=off, with_payload=True, with_vectors=True)
        pts += batch
        if off is None:
            break
    if srv.collection_exists(COLLECTION):
        srv.delete_collection(COLLECTION)
    srv.create_collection(COLLECTION, vectors_config=models.VectorParams(size=len(pts[0].vector),
                                                                         distance=models.Distance.COSINE))
    srv.create_payload_index(COLLECTION, "acl", models.PayloadSchemaType.KEYWORD)
    srv.upsert(COLLECTION, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in pts],
               wait=True)
    try:
        items = [it for it in load_golden(GOLDEN_PATH) if it.answerable and it.evidence]
        vecs = [runtime.embedder().encode_query(it.question) for it in items]
        callers = {"unfiltered": None, "public": ["public"],
                   f"{args.user} ({len(identity_for_user(args.user).principals) - 2} groups)":
                   sorted(identity_for_user(args.user).principals)}

        def query(v, pr):
            flt = None if pr is None else models.Filter(
                must=[models.FieldCondition(key="acl", match=models.MatchAny(any=pr))])
            return srv.query_points(COLLECTION, query=v, limit=30, query_filter=flt).points

        lat = {c: [] for c in callers}
        for pr in callers.values():
            for v in vecs[:5]:
                query(v, pr)
        for _ in range(3):
            for v in vecs:
                for c, pr in callers.items():
                    t0 = time.perf_counter()
                    query(v, pr)
                    lat[c].append((time.perf_counter() - t0) * 1000)
        same = all([p.id for p in query(v, callers_pr)] ==
                   [point_id(c) for c, _ in local.search(v, 30, frozenset(callers_pr))]
                   for v in vecs for callers_pr in [sorted(identity_for_user(args.user).principals)])
    finally:
        srv.delete_collection(COLLECTION)
    res = {"created_at": dt.datetime.now().isoformat(timespec="seconds"), "points": len(pts),
           "qdrant_server": args.url.split("//")[-1].split(":")[0], "payload_index": "acl (keyword)",
           "queries": len(vecs), "repeats": 3, "includes": "HTTP round trip to the local Docker container",
           "dense_search_ms": {c: {"p50": round(statistics.median(v), 1),
                                   "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 1)} for c, v in lat.items()},
           "filtered_results_equal_embedded_mode": same}
    out = PROJECT_ROOT / "eval" / "results" / f"server_filter_{dt.date.today().isoformat()}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    json.dump(res, sys.stdout, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
