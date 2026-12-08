"""Permission-aware retrieval: unauthorized chunks never become candidates, never reach
the reranker or the LLM, and are reported as "not found" on direct access."""

import json

import pytest
from fastapi.testclient import TestClient

from scirag import auth, runtime, service
from scirag.ingest import pipeline, reconcile
from scirag.rag import qa
from scirag.retrieval.modes import MODES, search
from scirag.storage.qdrant import QdrantStore
from scirag.storage.sqlite import SqliteStore

SALARY = """# Engineering Salary Bands 2026

## Bands
Salary band L4 is 150k to 180k. Salary band L5 is 185k to 230k. Salary band L6 is 240k to 300k.

## Review Cycle
Compensation reviews happen in March. Managers submit salary adjustments through the HR portal.
"""
RUNBOOK = """# Cache Outage Runbook

## Mitigation
When the Redis cache cluster fails, enable the read-through bypass flag and scale the API tier.
"""
HANDBOOK = """# Employee Handbook

## Time Off
Employees receive twenty days of paid time off. Salary is paid on the last business day of the month.
"""

Q_SALARY = "What is the salary band for L5 engineers?"


@pytest.fixture
def kb(settings, tmp_path):
    root = tmp_path / "kb"
    files = {"hr/salary-bands.md": (SALARY, ["group:hr", "group:finance"]),
             "engineering/cache-runbook.md": (RUNBOOK, ["group:engineering"]),
             "general/handbook.md": (HANDBOOK, ["group:employees"])}
    ids = {}
    for rel, (text, acl) in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        kb_name = rel.split("/")[0]
        ids[kb_name] = pipeline.import_file(p, kb=kb_name, acl=acl, root=root / kb_name)["paper_id"]
    keys = {
        "alice": auth.create_user("alice", groups=["engineering", "employees"]),
        "bob": auth.create_user("bob", groups=["hr", "employees"]),
        "carol": auth.create_user("carol", groups=["finance", "employees"]),
        "root": auth.create_user("root", admin=True),
    }
    return ids, keys


def _docs(hits) -> set[str]:
    return {h.paper_id for h in hits}


@pytest.mark.parametrize("mode", MODES)
def test_unauthorized_documents_are_never_candidates(kb, mode):
    ids, _ = kb
    alice = auth.identity_for_user("alice").principals
    bob = auth.identity_for_user("bob").principals
    assert ids["hr"] not in _docs(search(Q_SALARY, mode=mode, top_k=10, principals=alice).hits)
    assert ids["hr"] in _docs(search(Q_SALARY, mode=mode, top_k=10, principals=bob).hits)
    assert _docs(search(Q_SALARY, mode=mode, top_k=10).hits) == set()  # anonymous: public only


def test_filter_is_applied_inside_each_retriever(kb):
    ids, _ = kb
    alice = auth.identity_for_user("alice").principals
    qvec = runtime.embedder().encode_query(Q_SALARY)
    dense = runtime.vector_store().search(qvec, 50, alice)
    sparse = runtime.sqlite_store().fts_match('"salary" OR "band"', 50, alice)
    chunks = runtime.sqlite_store().get_chunks([c for c, _ in dense + sparse], None)
    assert dense and sparse and ids["hr"] not in {c["paper_id"] for c in chunks.values()}


def test_reranker_and_llm_never_see_unauthorized_text(kb, monkeypatch):
    seen_by_reranker, seen_by_llm = [], []
    real = runtime.reranker()

    class Spy:
        def score(self, query, texts):
            seen_by_reranker.extend(texts)
            return real.score(query, texts)

    monkeypatch.setattr(runtime, "reranker", lambda: Spy())
    alice = auth.identity_for_user("alice").principals
    qa.answer(Q_SALARY, principals=alice, abstain=False,
              chat_fn=lambda m: seen_by_llm.append(json.dumps(m)) or "Not in the evidence.")
    assert seen_by_reranker and not any("185k" in t for t in seen_by_reranker)
    assert seen_by_llm and "185k" not in seen_by_llm[0]


def test_group_removal_takes_effect_on_next_request(kb):
    ids, _ = kb
    runtime.sqlite_store().remove_member("hr", "bob")
    bob = auth.identity_for_user("bob").principals
    for mode in MODES:
        assert ids["hr"] not in _docs(search(Q_SALARY, mode=mode, top_k=10, principals=bob).hits)


def test_revoke_with_stale_vector_payload_still_does_not_leak(kb, monkeypatch):
    ids, _ = kb
    monkeypatch.setattr(QdrantStore, "set_acl", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    r = pipeline.change_acl(ids["hr"], revoke=["group:finance"])
    assert r["degraded"] == ["acl_payload_stale"] and r["acl"] == ["group:hr"]
    carol = auth.identity_for_user("carol").principals
    # Qdrant still says finance may read it, but hydration re-checks SQLite.
    stale = runtime.vector_store().search(runtime.embedder().encode_query(Q_SALARY), 50, carol)
    assert any(runtime.sqlite_store().get_chunks([c], None)[c]["paper_id"] == ids["hr"] for c, _ in stale)
    for mode in MODES:
        assert ids["hr"] not in _docs(search(Q_SALARY, mode=mode, top_k=10, principals=carol).hits)
    monkeypatch.undo()
    assert reconcile.check()["payload_drift"] > 0
    assert reconcile.repair()["after"]["consistent"]


def test_direct_access_to_unreadable_document_is_not_found(kb):
    ids, _ = kb
    alice = auth.identity_for_user("alice")
    for fn in (lambda: service.get_section(ids["hr"], who=alice),
               lambda: service.get_section(ids["hr"], "Bands", who=alice),
               lambda: service.inspect_document(ids["hr"], who=alice)):
        with pytest.raises(KeyError):
            fn()
    assert ids["hr"] not in {d["paper_id"] for d in service.list_documents(who=alice)}
    assert "185k" in service.get_section(ids["hr"], "Bands", who=auth.identity_for_user("bob"))["text"]


def test_empty_principal_set_sees_nothing(kb):
    for mode in MODES:
        assert search(Q_SALARY, mode=mode, top_k=10, principals=frozenset()).hits == []


def test_api_identity_comes_only_from_the_key(kb, settings, monkeypatch):
    from scirag.api.server import app

    ids, keys = kb
    c = TestClient(app)

    def hits(key=None, **body):
        r = c.post("/search", json={"query": Q_SALARY, "mode": "hybrid", **body},
                   headers={"X-API-Key": key} if key else {})
        return r.status_code, {h["paper_id"] for h in r.json().get("hits", [])}

    assert hits() == (200, set())
    assert hits(keys["alice"])[1] & {ids["hr"]} == set()
    assert ids["hr"] in hits(keys["bob"])[1]
    assert hits("sk-scirag-forged")[0] == 401
    assert hits(keys["alice"], user_id="bob")[0] == 422  # no way to claim another identity
    h = {"X-API-Key": keys["alice"]}
    assert c.get(f"/documents/{ids['hr']}", headers=h).status_code == 404
    assert c.get(f"/documents/{ids['hr']}/sections", headers=h).status_code == 404
    assert c.get(f"/documents/{ids['hr']}", headers={"X-API-Key": keys["bob"]}).status_code == 200
    settings.security.allow_writes = True
    assert c.delete(f"/documents/{ids['hr']}", headers={"X-API-Key": keys["bob"]}).status_code == 403
    assert c.post(f"/documents/{ids['hr']}/acl", json={"grant": ["public"]}, headers=h).status_code == 403
    assert c.get("/admin/consistency", headers={"X-API-Key": keys["root"]}).json()["consistent"]

    settings.auth.required = True
    assert hits()[0] == 401
    monkeypatch.setattr(SqliteStore, "user_by_key_hash", lambda *a: (_ for _ in ()).throw(OSError("db locked")))
    assert hits(keys["bob"])[0] == 503  # fail closed, never fall back to anonymous


def test_mcp_identity_from_environment(kb, monkeypatch):
    from scirag.mcp.tools import call_tool

    ids, keys = kb

    def call(name, **args):
        r = call_tool(name, args)
        return r["isError"], json.loads(r["content"][0]["text"])

    monkeypatch.setenv("SCIRAG_API_KEY", keys["alice"])
    _, res = call("search_papers", query=Q_SALARY, top_k=10)
    assert ids["hr"] not in {h["paper_id"] for h in res["hits"]}
    err, res = call("get_section", paper_id=ids["hr"])
    assert err and res["error"] == "not_found_or_invalid"
    monkeypatch.setenv("SCIRAG_API_KEY", keys["bob"])
    _, res = call("search_papers", query=Q_SALARY, top_k=10)
    assert ids["hr"] in {h["paper_id"] for h in res["hits"]}
    monkeypatch.setenv("SCIRAG_API_KEY", "bogus")
    err, res = call("list_papers")
    assert err and res["error"] == "unauthenticated"
