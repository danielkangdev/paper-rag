"""Versioned indexing, incremental updates, and recovery from partial failures.

Each failure test checks two things: readers never see a half-written version while
the failure is in place, and ``reconcile.repair`` restores full consistency.
"""

import sqlite3

import pytest

from scirag import runtime
from scirag.ingest import pipeline, reconcile
from scirag.retrieval.modes import MODES, search
from scirag.storage.qdrant import QdrantStore
from scirag.storage.sqlite import SqliteStore

DOC_V1 = """# Database Failover Runbook

## Detection
The primary Postgres cluster is monitored by the heartbeat checker every ten seconds.
Three missed heartbeats page the on-call engineer through the incident channel.

## Promotion
Promote the standby replica with the promote command and repoint the connection pooler.
Verify replication lag is below one second before promoting.

## Rollback
If promotion fails, restore traffic to the original primary and open a severity two incident.
"""

DOC_V2 = DOC_V1.replace(
    "Promote the standby replica with the promote command and repoint the connection pooler.",
    "Promote the standby replica using the orchestrator failover button; the pooler is repointed automatically.",
)


def _boom(*_a, **_k):
    raise RuntimeError("injected failure")


@pytest.fixture
def doc(settings, tmp_path):
    root = tmp_path / "kb"
    (root / "engineering").mkdir(parents=True)
    path = root / "engineering" / "failover.md"
    path.write_text(DOC_V1, encoding="utf-8")
    r = pipeline.import_file(path, kb="public", root=root)
    assert r["status"] == "indexed" and r["version"] == 1
    return r["paper_id"], path, root


def _texts(query: str, mode: str = "hybrid") -> list[tuple[int, str]]:
    return [(h.version, h.text) for h in search(query, mode=mode, top_k=10, principals=None).hits]


def test_unchanged_import_is_skipped_without_embedding(doc, monkeypatch):
    pid, path, root = doc
    monkeypatch.setattr(runtime, "embedder", _boom)  # skipping must not need the model
    r = pipeline.import_file(path, kb="public", root=root)
    assert r["status"] == "skipped" and r["version"] == 1
    assert [e["outcome"] for e in runtime.sqlite_store().index_rows(pid)] == ["indexed", "skipped"]


def test_edit_makes_new_version_and_reuses_unchanged_vectors(doc):
    pid, path, root = doc
    path.write_text(DOC_V2, encoding="utf-8")
    r = pipeline.import_file(path, kb="public", root=root)
    assert r["status"] == "indexed" and (r["previous_version"], r["version"]) == (1, 2)
    assert r["reused"] >= 1 and r["embedded"] >= 1 and r["reused"] + r["embedded"] == r["chunks"]
    store = runtime.sqlite_store()
    assert {c.version for c in store.all_chunks()} == {2}
    assert store.counts()["chunk"] == r["chunks"] == runtime.vector_store().count()
    for mode in MODES:
        texts = " ".join(t for _, t in _texts("promote standby orchestrator failover", mode))
        assert "orchestrator failover button" in texts and "promote command" not in texts, mode
    assert reconcile.check()["consistent"]


def test_vector_store_failure_keeps_old_version_until_reconcile(doc, monkeypatch):
    pid, path, root = doc
    path.write_text(DOC_V2, encoding="utf-8")
    monkeypatch.setattr(QdrantStore, "upsert", _boom)
    r = pipeline.import_file(path, kb="public", root=root)
    assert r["status"] == "pending" and r["degraded"] == ["vector_store_unavailable"]
    assert r["version"] == 1 and r["pending_version"] == 2
    for mode in MODES:  # the staged v2 rows are invisible; v1 is still served everywhere
        hits = _texts("promote standby replica", mode)
        assert hits and all(v == 1 for v, _ in hits), mode
    doc_row = runtime.sqlite_store().get_doc(pid)
    assert doc_row["status"] == "failed" and "vector_store_unavailable" in doc_row["last_error"]
    assert pid in reconcile.check()["unfinished_documents"]

    monkeypatch.undo()
    out = reconcile.repair()
    assert out["repaired"]["completed"] == [pid] and out["after"]["consistent"]
    assert runtime.sqlite_store().get_doc(pid)["version"] == 2
    assert all(v == 2 for v, _ in _texts("promote standby replica"))


def test_crash_between_vector_write_and_flip(doc, monkeypatch):
    pid, path, root = doc
    path.write_text(DOC_V2, encoding="utf-8")
    monkeypatch.setattr(SqliteStore, "activate", _boom)
    with pytest.raises(RuntimeError):
        pipeline.import_file(path, kb="public", root=root)
    assert runtime.sqlite_store().get_doc(pid)["status"] == "indexing"
    # v2 points already exist in Qdrant, but hydration checks the version in SQLite.
    assert runtime.vector_store().count() > runtime.sqlite_store().get_doc(pid)["n_chunks"]
    assert all(v == 1 for v, _ in _texts("promote standby replica", "dense"))

    monkeypatch.undo()
    out = reconcile.repair()
    assert out["repaired"]["completed"] == [pid] and out["after"]["consistent"]
    assert out["repaired"]["embedded"] == 0  # every v2 vector already existed or was reusable


def test_failed_cleanup_leaves_stale_points_that_readers_ignore(doc, monkeypatch):
    pid, path, root = doc
    path.write_text(DOC_V2, encoding="utf-8")
    monkeypatch.setattr(QdrantStore, "delete_other_versions", _boom)
    r = pipeline.import_file(path, kb="public", root=root)
    assert r["status"] == "indexed" and r["degraded"] == ["stale_vectors_pending_cleanup"]
    assert all(v == 2 for v, _ in _texts("promote standby replica", "dense"))
    assert reconcile.check()["orphan_vectors"] > 0
    monkeypatch.undo()
    assert reconcile.repair()["after"]["consistent"]


def test_delete_with_vector_store_down_is_immediately_invisible(doc, monkeypatch):
    from scirag import service

    pid, _, _ = doc
    monkeypatch.setattr(QdrantStore, "delete_paper", _boom)
    r = pipeline.delete_document(pid)
    assert r["deleted"] and r["status"] == "deleting"
    for mode in MODES:
        assert _texts("promote standby replica", mode) == [], mode
    with pytest.raises(KeyError):
        service.get_section(pid, who=service.ANONYMOUS)
    monkeypatch.undo()
    out = reconcile.repair()
    assert out["repaired"]["purged"] == [pid] and out["after"]["consistent"]
    assert runtime.vector_store().count() == 0 and runtime.sqlite_store().get_doc(pid) is None


def test_repair_is_idempotent(doc, monkeypatch):
    _, path, root = doc
    path.write_text(DOC_V2, encoding="utf-8")
    monkeypatch.setattr(QdrantStore, "upsert", _boom)
    pipeline.import_file(path, kb="public", root=root)
    monkeypatch.undo()
    assert reconcile.repair()["after"]["consistent"]
    second = reconcile.repair()["repaired"]
    assert second == {"purged": [], "completed": [], "embedded": 0, "reused": 0,
                      "orphans_deleted": 0, "payloads_fixed": 0}


def test_missing_vectors_are_rebuilt_from_sqlite(doc):
    pid, _, _ = doc
    runtime.vector_store().delete_paper(pid)  # e.g. Qdrant volume lost
    assert reconcile.check()["missing_vectors"] > 0
    out = reconcile.repair()
    assert out["after"]["consistent"] and out["repaired"]["embedded"] > 0


def test_update_document_rereads_source(doc):
    pid, path, _ = doc
    from scirag import service
    from scirag.auth import OPERATOR

    assert service.update_document(pid, who=OPERATOR)["status"] == "skipped"
    path.write_text(DOC_V2, encoding="utf-8")
    assert service.update_document(pid, who=OPERATOR)["version"] == 2


def test_database_from_first_release_is_migrated(tmp_path):
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE paper (paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, authors TEXT NOT NULL DEFAULT '[]',
            year INTEGER, abstract TEXT, source TEXT, pdf_path TEXT, n_chunks INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE chunk (chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, section TEXT NOT NULL,
            section_idx INTEGER NOT NULL, page INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL, title TEXT NOT NULL DEFAULT '');
        INSERT INTO paper(paper_id, title, n_chunks) VALUES ('arxiv:1', 'Old', 1);
        INSERT INTO chunk VALUES ('c1', 'arxiv:1', 'Intro', 0, 1, 0, 'legacy text about retrieval', 'Old');
    """)
    conn.close()
    store = SqliteStore(db)
    assert store.get_doc("arxiv:1")["acl"] == ["public"]
    assert store.get_doc("arxiv:1")["version"] == 1
    assert set(store.get_chunks(["c1"], frozenset({"public"}))) == {"c1"}
    assert store.chunks_for_version("arxiv:1", 1)[0].text == "legacy text about retrieval"
