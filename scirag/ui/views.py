"""HTML for the UI, kept free of Gradio so it can be tested without a browser.

Titles, passages and answers come from documents and from the LLM, so everything is
escaped here. Citation buttons carry a chunk id; the server checks the reader's
permissions again when one is clicked.
"""

from __future__ import annotations

import base64
import re
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

from .. import service
from ..auth import Identity

_TAG_RE = re.compile(r"\[E(\d+)\]")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_WORD_RE = re.compile(r"\w+")
_MIN_RUN = 4  # words in a row that must match before they are highlighted

EMPTY_ANSWER = '<p class="hint">Ask something, or pick one of the examples.</p>'
EMPTY_SOURCE = '<p class="hint">Click a citation to open the page it came from.</p>'


def _where(section: str, page: int | None) -> str:
    return f"§{escape(section)}" + (f", p.{page}" if page else "")


def _cite_button(n: int, chunk_id: str) -> str:
    return (f'<button type="button" class="cite" data-chunk="{escape(chunk_id)}" '
            f'aria-label="Open source {n}">{n}</button>&NoBreak;')  # keeps "." with the number


def _card(n: int, item: dict, text: str = "") -> str:
    snippet = f'<span class="snippet">{escape(text)}</span>' if text else ""
    return (f'<button type="button" class="source" data-chunk="{escape(item["chunk_id"])}">'
            f'<span class="num">{n}</span><span><b>{escape(item["title"])}</b>'
            f'<span class="where">{_where(item["section"], item["page"])}</span>{snippet}</span></button>')


def _shell(who: Identity, badge: str, tone: str, body: str) -> str:
    name = escape(who.user_id or "anonymous")
    return (f'<div class="status"><span class="badge {tone}">{badge}</span>'
            f'<span class="where">asked as <b>{name}</b></span></div>{body}')


def _paragraphs(text: str) -> str:
    return "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in re.split(r"\n\s*\n", text) if p.strip())


def answer_html(res: dict, who: Identity) -> str:
    """An answer whose ``[E2]`` tags are buttons numbered in order of appearance."""
    if res["abstained"]:
        note = '<p class="hint">Refused before the language model was called.</p>'
        return _shell(who, "No answer", "refused", f'<div class="refusal">{_paragraphs(escape(res["answer"]))}</div>{note}')

    cites = res["citations"]
    number = {c["tag"]: i for i, c in enumerate(cites, 1)}
    chunk = {c["tag"]: c["chunk_id"] for c in cites}

    def button(m: re.Match) -> str:
        tag = f"E{m.group(1)}"
        return _cite_button(number[tag], chunk[tag]) if tag in number else ""

    text = _BOLD_RE.sub(r"<b>\1</b>", escape(res.get("answer_tagged") or res["answer"]))
    body = f'<div class="answer">{_paragraphs(_TAG_RE.sub(button, text))}</div>'
    if cites:
        body += "<h4>Sources</h4>" + "".join(_card(i, c) for i, c in enumerate(cites, 1))
    if "llm_unavailable" in res["degraded"]:
        return _shell(who, "Passages only", "low", body)
    if res.get("confidence") == "low":
        return _shell(who, "Weak evidence", "low", body)
    return _shell(who, "Answered", "ok", body)


def search_html(res: dict, who: Identity, max_chars: int = 220) -> str:
    hits = res["hits"]
    if not hits:
        return _shell(who, "Nothing found", "refused", "")
    cards = "".join(
        _card(i, h, h["text"] if len(h["text"]) <= max_chars else h["text"][:max_chars].rsplit(" ", 1)[0] + " …")
        for i, h in enumerate(hits, 1))
    return _shell(who, f"{len(hits)} passages", "ok", cards)


def reach_html(who: Identity) -> str:
    """What this person can search, by knowledge bank. Hidden documents are not mentioned."""
    banks: dict[str, int] = {}
    for d in service.list_documents(who=who):
        banks[d["kb"]] = banks.get(d["kb"], 0) + 1
    parts = " · ".join(f"{escape(kb)} {n}" for kb, n in sorted(banks.items(), key=lambda x: (x[0] != "public", x[0])))
    return f'<p class="reach">Can search <b>{sum(banks.values())}</b> documents: {parts or "none"}</p>'


# ---- source viewer ----------------------------------------------------------------
def _norm(words: list[str]) -> list[str]:
    return ["".join(_WORD_RE.findall(w)).lower() for w in words]


def _runs(page_words: list[str], passage: str) -> list[tuple[int, int]]:
    """Index ranges of ``page_words`` that also appear, in order, in ``passage``."""
    m = SequenceMatcher(None, _norm(page_words), _norm(passage.split()), autojunk=False)
    return [(b.a, b.a + b.size) for b in m.get_matching_blocks() if b.size >= _MIN_RUN]


def highlight_boxes(page, passage: str) -> list[tuple[float, float, float, float]]:
    """Rectangles (as fractions of the page) covering the passage's words, one per text line."""
    words = page.get_text("words")
    lines: dict[tuple, list[float]] = {}
    for start, end in _runs([w[4] for w in words], passage):
        for x0, y0, x1, y1, _, block, line, _ in words[start:end]:
            box = lines.setdefault((block, line), [x0, y0, x1, y1])
            box[:] = [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]
    r = page.rect
    return [((x0 - r.x0) / r.width, (y0 - r.y0) / r.height, (x1 - x0) / r.width, (y1 - y0) / r.height)
            for x0, y0, x1, y1 in lines.values()]


def _pdf_page(path: Path, page_no: int, passage: str) -> str:
    import pymupdf

    with pymupdf.open(path) as doc:
        if not 1 <= page_no <= len(doc):
            raise ValueError(f"page {page_no} is outside the file")
        page = doc[page_no - 1]
        png = base64.b64encode(page.get_pixmap(dpi=130).tobytes("png")).decode("ascii")
        marks = "".join(f'<i style="left:{x:.2%};top:{y:.2%};width:{w:.2%};height:{h:.2%}"></i>'
                        for x, y, w, h in highlight_boxes(page, passage))
    # Inlined, not served as a file: a page image must not outlive the permission check.
    return f'<div class="page"><img alt="Page {page_no}" src="data:image/png;base64,{png}">{marks}</div>'


def _original_link(p: dict) -> str:
    url = p["source_url"] or ""
    if not url and p["paper_id"].startswith("arxiv:"):
        url = f"https://arxiv.org/pdf/{p['paper_id'].removeprefix('arxiv:')}#page={p['page']}"
    if not url.startswith(("https://", "http://")):
        return ""
    return f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">Open the original</a>'


def source_html(chunk_id: str, who: Identity) -> str:
    """The cited PDF page with the passage marked, or the passage text for other formats."""
    try:
        p = service.get_passage(chunk_id, who=who)
    except KeyError:
        name = escape(who.user_id or "anonymous")
        return f'<p class="hint">Not found for <b>{name}</b>.</p>'
    body = ""
    path = Path(p["local_source"] or "")
    if p["page"] and path.suffix.lower() == ".pdf" and path.is_file():
        try:
            body = _pdf_page(path, p["page"], p["text"])
        except (ValueError, RuntimeError):  # changed or damaged file: the indexed text still works
            body = ""
    if not body:
        body = f'<blockquote>{_paragraphs(escape(p["text"]))}</blockquote>'
    return (f'<div class="source-head"><b>{escape(p["title"])}</b><span class="where">'
            f'{_where(p["section"], p["page"])}</span>{_original_link(p)}</div>{body}')
