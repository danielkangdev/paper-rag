"""Browser UI: citations open the right page, and permissions hold on every click."""

import inspect

import pytest

from scirag import auth, cli, runtime, service
from scirag.ingest import pipeline
from scirag.rag import llm
from scirag.ui import views

from .conftest import fake_chat

SALARY = """# Engineering Salary Bands 2026

## Bands
Salary band L4 is 150k to 180k. Salary band L5 is 185k to 230k. Salary band L6 is 240k to 300k.
"""
ANON = auth.ANONYMOUS


@pytest.fixture
def salary(corpus, tmp_path):
    p = tmp_path / "kb" / "bands.md"
    p.parent.mkdir()
    p.write_text(SALARY, encoding="utf-8")
    pid = pipeline.import_file(p, kb="hr", acl=["group:finance"], root=p.parent)["paper_id"]
    auth.create_user("alice", groups=["engineering"])
    auth.create_user("carol", groups=["finance"])
    return runtime.sqlite_store().chunks_for_paper(pid)[0].chunk_id


def _chunk(paper_id: str, word: str):
    return next(c for c in runtime.sqlite_store().chunks_for_paper(paper_id) if word in c.text)


# ---- passages and permissions -------------------------------------------------------
def test_passage_is_not_found_without_permission(salary):
    alice, carol = auth.identity_for_user("alice"), auth.identity_for_user("carol")
    assert "185k" in service.get_passage(salary, who=carol)["text"]
    for who in (alice, ANON):
        with pytest.raises(KeyError):
            service.get_passage(salary, who=who)
        out = views.source_html(salary, who)
        assert "Not found" in out and "185k" not in out and "Salary" not in out
    assert views.source_html(salary, alice) == views.source_html("no-such-chunk", alice)


def test_reach_counts_only_readable_documents(salary):
    assert "hr" not in views.reach_html(auth.identity_for_user("alice"))
    assert "hr 1" in views.reach_html(auth.identity_for_user("carol"))


# ---- page viewer ----------------------------------------------------------------------
def test_pdf_source_shows_the_page_with_the_passage_marked(corpus):
    c = _chunk(corpus[0], "Reflection tokens are special")
    out = views.source_html(c.chunk_id, ANON)
    assert "data:image/png;base64," in out and "<i style=" in out


def test_highlight_covers_the_passage_and_nothing_else(corpus):
    import pymupdf

    c = _chunk(corpus[0], "Reflection tokens are special")
    path = service.get_passage(c.chunk_id)["local_source"]
    with pymupdf.open(path) as doc:
        page = doc[c.page - 1]
        boxes = views.highlight_boxes(page, "Reflection tokens are special vocabulary items.")
        assert len(boxes) == 1
        x, y, w, h = boxes[0]
        r = page.rect
        marked = page.get_textbox(pymupdf.Rect(x * r.width, y * r.height, (x + w) * r.width, (y + h) * r.height))
        assert "Reflection tokens are special vocabulary items" in marked
        assert views.highlight_boxes(page, "words that this page does not have at all") == []


def test_missing_pdf_falls_back_to_the_indexed_text(corpus, tmp_path):
    c = _chunk(corpus[0], "Reflection tokens are special")
    for f in (tmp_path / "pdfs").glob("*.pdf"):
        f.unlink()
    out = views.source_html(c.chunk_id, ANON)
    assert "Reflection tokens are special" in out and "<img" not in out


# ---- answers ----------------------------------------------------------------------------
def test_answer_citations_are_numbered_by_appearance_and_open_their_chunk():
    res = {"abstained": False, "degraded": [], "answer": "", "confidence": "high",
           "answer_tagged": "First [E3]. Second [E1]. Again [E3]. Gone [E9].",
           "citations": [{"tag": "E3", "chunk_id": "c3", "title": "T3", "section": "S", "page": 2},
                         {"tag": "E1", "chunk_id": "c1", "title": "T1", "section": "S", "page": None}]}
    out = views.answer_html(res, ANON)
    assert out.count('class="cite" data-chunk="c3" aria-label="Open source 1"') == 2
    assert out.count('class="cite" data-chunk="c1" aria-label="Open source 2"') == 1
    assert "[E" not in out and "p.2" in out and "p.None" not in out
    assert "First " in out and "</button>&NoBreak;. Second" in out  # the period stays on the line of its number


def test_document_and_model_text_is_escaped():
    bad = "<img src=x onerror=alert(1)>"
    cite = {"tag": "E1", "chunk_id": '"><script>', "title": bad, "section": bad, "page": 1}
    res = {"abstained": False, "degraded": [], "answer": "", "answer_tagged": f"{bad} [E1]", "citations": [cite]}
    hit = {**cite, "text": bad}
    for out in (views.answer_html(res, ANON), views.search_html({"hits": [hit]}, ANON)):
        assert "<img" not in out and "<script" not in out


def test_unsafe_source_link_is_dropped():
    p = {"paper_id": "doc:x", "page": None, "source_url": "javascript:alert(1)"}
    assert views._original_link(p) == ""


def test_refusal_says_the_model_was_not_called(corpus):
    out = views.answer_html(service.ask("zebra migration weather stock"), ANON)
    assert "No answer" in out and "before the language model was called" in out and "data-chunk" not in out


# ---- the Gradio app ------------------------------------------------------------------------
@pytest.fixture
def app(salary):
    pytest.importorskip("gradio")
    from scirag.ui import app

    return app


def test_ask_then_open_a_citation(app, monkeypatch):
    monkeypatch.setattr(llm, "chat", fake_chat)
    answer, source = app.on_ask("How do reflection tokens trigger retrieval?", "alice", app.ANSWER)
    assert "asked as <b>alice</b>" in answer and 'class="cite"' in answer and source == views.EMPTY_SOURCE
    assert runtime.sqlite_store().query_rows()[-1]["interface"] == "ui"


def test_same_search_differs_by_person(app):
    q = "salary band L5"
    assert "185k" in app.on_ask(q, "carol", app.SEARCH)[0]
    assert "185k" not in app.on_ask(q, "alice", app.SEARCH)[0]


def test_switching_person_clears_the_screen(app):
    assert app.on_person("alice")[1:] == (views.EMPTY_ANSWER, views.EMPTY_SOURCE)


def test_operator_and_disabled_users_cannot_be_chosen(app):
    runtime.sqlite_store().set_user_disabled("alice", True)
    assert [name for _, name in app.people()] == ["anonymous", "carol"]
    for name in ("alice", "operator", ""):
        with pytest.raises(auth.AuthError):
            app.who_is(name)


def test_ui_listens_on_this_machine_only(app, monkeypatch):
    seen = {}
    monkeypatch.setattr(app.gr.Blocks, "launch", lambda self, **kw: seen.update(kw))
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SHARE", "true")
    app.run(7999)
    assert seen["server_name"] == "127.0.0.1" and seen["share"] is False
    assert "host" not in inspect.signature(app.run).parameters
    with pytest.raises(SystemExit):
        cli.main(["ui", "--host", "0.0.0.0"])
