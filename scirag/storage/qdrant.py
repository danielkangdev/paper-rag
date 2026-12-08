"""Qdrant vector index for chunks.

Default is qdrant-client's embedded local mode (``path=./data/qdrant``), so no
server or Docker is required; set ``qdrant.url`` to use a Qdrant server.

Payload per point: ``chunk_id``, ``paper_id``, ``version`` and ``acl`` (the
document's principals). Chunk text lives in SQLite. The ``acl`` payload lets
Qdrant drop unauthorized points *during* the ANN search; SQLite stays the source
of truth and re-checks every hit, so a stale payload can only hide a document,
never leak one.
"""

from __future__ import annotations

import uuid

_NS = uuid.UUID("6f1c3b8e-2d4a-4b8e-9a51-5c0f2e7d9a10")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


class QdrantStore:
    def __init__(self, *, url: str | None, path: str, collection: str, dim: int):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url) if url else QdrantClient(path=path)
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )

    @staticmethod
    def _paper_filter(paper_id: str, *, version_not: int | None = None):
        from qdrant_client import models

        must = [models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]
        must_not = []
        if version_not is not None:
            must_not.append(models.FieldCondition(key="version", match=models.MatchValue(value=version_not)))
        return models.Filter(must=must, must_not=must_not or None)

    def upsert(self, items: list[tuple[str, str, int, list[str], list[float]]]) -> int:
        """items: (chunk_id, paper_id, version, acl, vector). Idempotent (deterministic point ids)."""
        from qdrant_client import models

        points = [
            models.PointStruct(id=point_id(cid), vector=vec,
                               payload={"chunk_id": cid, "paper_id": pid, "version": ver, "acl": list(acl)})
            for cid, pid, ver, acl, vec in items
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)
        return len(points)

    def delete_paper(self, paper_id: str) -> None:
        from qdrant_client import models

        self.client.delete(self.collection, points_selector=models.FilterSelector(
            filter=self._paper_filter(paper_id)), wait=True)

    def delete_other_versions(self, paper_id: str, keep_version: int) -> None:
        from qdrant_client import models

        self.client.delete(self.collection, points_selector=models.FilterSelector(
            filter=self._paper_filter(paper_id, version_not=keep_version)), wait=True)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        from qdrant_client import models

        if chunk_ids:
            self.client.delete(self.collection, points_selector=models.PointIdsList(
                points=[point_id(c) for c in chunk_ids]), wait=True)

    def set_acl(self, paper_id: str, acl: list[str]) -> None:
        self.client.set_payload(self.collection, payload={"acl": list(acl)},
                                points=self._paper_filter(paper_id), wait=True)

    def set_point_payload(self, chunk_ids: list[str], payload: dict) -> None:
        if chunk_ids:
            self.client.set_payload(self.collection, payload=payload,
                                    points=[point_id(c) for c in chunk_ids], wait=True)

    def get_vectors(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        pts = self.client.retrieve(self.collection, ids=[point_id(c) for c in chunk_ids],
                                   with_payload=True, with_vectors=True)
        return {p.payload["chunk_id"]: list(p.vector) for p in pts if p.vector is not None}

    def search(self, vector: list[float], top_k: int,
               principals: frozenset[str] | None = frozenset({"public"})) -> list[tuple[str, float]]:
        from qdrant_client import models

        flt = None
        if principals is not None:
            if not principals:
                return []
            flt = models.Filter(must=[models.FieldCondition(
                key="acl", match=models.MatchAny(any=sorted(principals)))])
        res = self.client.query_points(self.collection, query=vector, limit=top_k, with_payload=True,
                                       query_filter=flt)
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def scan(self) -> dict[str, dict]:
        """chunk_id -> payload for every point (reconcile; fine at this corpus size)."""
        out: dict[str, dict] = {}
        offset = None
        while True:
            pts, offset = self.client.scroll(self.collection, limit=1024, offset=offset,
                                             with_payload=True, with_vectors=False)
            for p in pts:
                out[p.payload["chunk_id"]] = dict(p.payload)
            if offset is None:
                return out

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def close(self) -> None:
        self.client.close()
