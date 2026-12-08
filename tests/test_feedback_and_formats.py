"""Multi-format parsing, the feedback loop, and usage metrics."""

import json

import pytest
from fastapi.testclient import TestClient

from scirag import auth, metrics, runtime, service
from scirag.ingest import pipeline
from scirag.ingest.doc_parsers import (
    parse_chat,
    parse_markdown,
    parse_meeting,
    parse_text,
    split_markdown,
)

from .conftest import fake_chat

MEETING = {
    "type": "meeting", "title": "Payments Weekly Sync", "date": "2026-11-03",
    "source_url": "https://docs.example.internal/meetings/payments-1103",
    "attendees": ["Dana", "Lee"],
    "agenda": [
        {"topic": "Settlement delays", "notes": [
            {"speaker": "Dana", "text": "Settlement batches to the acquiring bank ran four hours late on Monday."},
            {"speaker": "Lee", "text": "Root cause was the reconciliation job holding a table lock."}]},
        {"topic": "Q4 launch", "notes": [{"speaker": "Lee", "text": "Apple Pay launch moves to December 9."}]},
    ],
    "action_items": [{"owner": "Lee", "task": "Split the reconciliation job into batches", "due": "2026-11-10"}],
}
CHAT = {
    "type": "chat", "channel": "#finance-ops", "source_url": "https://chat.example.internal/finance-ops",
    "messages": [
        {"ts": "2026-11-03T09:12", "user": "maria", "text": "Are travel expenses over 500 USD pre-approved?"},
        {"ts": "2026-11-03T09:15", "user": "tom", "text": "Yes, anything over 500 USD needs VP pre-approval."},
        {"ts": "2026-11-04T10:00", "user": "maria", "text": "Q4 budget freeze starts November 20."},
    ],
}


def test_markdown_front_matter_title_and_sections():
    d = parse_markdown("---\nsource_url: https://x/y\n---\n# Title Here\nLead para.\n\n## A\nBody a.\n\n## B\nBody b.\n",
                       "fallback")
    assert d.title == "Title Here" and d.source_url == "https://x/y"
    assert [s.name for s in split_markdown(d.markdown)] == ["Overview", "A", "B"]


def test_text_meeting_and_chat_become_sections():
    t = parse_text("Expense Policy\n\nSCOPE\nApplies to all staff.\n\nLIMITS\nMeals up to 60 USD.", "x")
    assert t.title == "Expense Policy" and [s.name for s in split_markdown(t.markdown)] == ["Scope", "Limits"]
    m = parse_meeting(MEETING, "x")
    assert m.title == "Payments Weekly Sync (2026-11-03)"
    names = [s.name for s in split_markdown(m.markdown)]
    assert names == ["Attendees", "Settlement delays", "Q4 launch", "Action Items"]
    assert "Lee: Root cause was the reconciliation job" in m.markdown
    c = parse_chat(CHAT, "x")
    assert [s.name for s in split_markdown(c.markdown)] == ["#finance-ops 2026-11-03", "#finance-ops 2026-11-04"]


def test_imported_meeting_is_cited_by_topic_without_page(settings, tmp_path):
    p = tmp_path / "payments-sync.json"
    p.write_text(json.dumps(MEETING), encoding="utf-8")
    r = pipeline.import_file(p, kb="public")
    assert r["status"] == "indexed"
    doc = runtime.sqlite_store().get_doc(r["paper_id"])
    assert doc["source"] == "meeting" and doc["source_url"] == MEETING["source_url"]
    assert doc["content_hash"].startswith("sha256:")
    hit = service.search("why were settlement batches late", mode="sparse", top_k=1)["hits"][0]
    assert hit["section"] == "Settlement delays" and hit["page"] == 0
    assert hit["source_url"] == MEETING["source_url"] and hit["version"] == 1


@pytest.fixture
def answered(corpus):
    return service.ask("How does the retrieve token trigger retrieval?", who=auth.ANONYMOUS, interface="api")


def test_feedback_is_linked_to_the_query(answered, monkeypatch):
    qid = answered["query_id"]
    assert qid
    r = service.submit_feedback(qid, -1, reason="wrong_citation", comment="E2 does not say this")
    assert r["rating"] == -1
    with pytest.raises(ValueError):
        service.submit_feedback(qid, 5)
    with pytest.raises(ValueError):
        service.submit_feedback(qid, 1, reason="meh")
    with pytest.raises(KeyError):
        service.submit_feedback("nope", 1)


def test_users_cannot_rate_other_users_queries(corpus):
    auth.create_user("u1")
    auth.create_user("u2")
    qid = service.search("reflection tokens", who=auth.identity_for_user("u1"))["query_id"]
    with pytest.raises(KeyError):
        service.submit_feedback(qid, -1, who=auth.identity_for_user("u2"))
    service.submit_feedback(qid, 1, who=auth.identity_for_user("u1"))


def test_negative_feedback_exports_eval_candidates(answered, tmp_path):
    service.submit_feedback(answered["query_id"], -1, reason="incorrect")
    out = service.export_feedback_candidates(tmp_path / "cand.jsonl", who=auth.OPERATOR)
    assert out["candidates"] == 1
    row = json.loads((tmp_path / "cand.jsonl").read_text(encoding="utf-8"))
    assert row["question"] == answered["question"] and row["answerable"] is None
    assert row["reason"] == "incorrect" and row["retrieved"] and row["retrieved"][0]["text"]


def test_usage_stats_and_prometheus_metrics(corpus, monkeypatch):
    from scirag.api.server import app
    from scirag.rag import llm

    metrics.reset()
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: fake_chat(messages))
    c = TestClient(app)
    qid = c.post("/ask", json={"question": "How does the retrieve token trigger retrieval?"}).json()["query_id"]
    c.post("/ask", json={"question": "What is the stock price of NVIDIA tomorrow?"})
    c.post("/search", json={"query": "bm25 saturation", "mode": "sparse"})
    assert c.post("/feedback", json={"query_id": qid, "rating": 1, "reason": "helpful"}).status_code == 200
    service.search("bm25", interface="cli")

    s = service.stats(who=auth.OPERATOR)
    assert s["by_interface"] == {"api": {"ask": 2, "search": 1}, "cli": {"search": 1}}
    assert s["ask_abstention_rate"] == 0.5 and s["feedback"]["positive"] == 1
    assert s["feedback"]["coverage_of_asks"] == 0.5
    assert s["embeddings"]["computed"] > 0

    text = c.get("/metrics").text
    assert 'scirag_requests_total{interface="api",op="ask",outcome="ok"} 2' in text
    assert 'scirag_request_latency_ms_count{interface="api",op="search"} 1' in text
    assert 'scirag_documents{status="ready"} 2' in text
    with pytest.raises(auth.Forbidden):
        service.stats(who=auth.ANONYMOUS)


def test_query_log_failure_does_not_fail_the_request(corpus, monkeypatch):
    from scirag.storage.sqlite import SqliteStore

    metrics.reset()
    monkeypatch.setattr(SqliteStore, "log_query", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    res = service.search("reflection tokens")
    assert res["hits"] and res["query_id"] is None
    assert "scirag_log_errors_total 1" in metrics.prometheus_text()
