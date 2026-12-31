"""README figures as SVG, in a light and a dark version.

    python -m scirag.eval.figures            # write docs/img/*-{light,dark}.svg
    python -m scirag.eval.figures --check    # fail if a committed figure is out of date

Measured values are read from eval/results/*.json, so none of them is typed by hand. The
colors mean the same everywhere, also in the browser UI: yellow is evidence that was
found, pink is a refusal or text the reader may not see, blue is a permission check.
"""

from __future__ import annotations

import hashlib
import json
import sys
from html import escape
from pathlib import Path

from ..config import PROJECT_ROOT
from .report import RESULTS_DIR

OUT = PROJECT_ROOT / "docs" / "img"
WIDTH = 820  # GitHub shows a README about this wide, so text keeps its size
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
SERIF = "Charter,'Bitstream Charter',Georgia,Cambria,'Times New Roman',serif"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#1b2550", "soft": "#5a648a", "line": "#cdd5ea", "desk": "#e7edfb",
              "page": "#ffffff", "print": "#c5cfe8", "mark": "#ffd93b", "on_mark": "#1b2550", "mark_print": "#a5860f",
              "no": "#ff86a5", "blue": "#2f5fe0"},
    "dark": {"bg": "#0d1117", "ink": "#e9edfb", "soft": "#a4aece", "line": "#35405e", "desk": "#161f36",
             "page": "#222d4a", "print": "#46547c", "mark": "#ffd93b", "on_mark": "#1b2550", "mark_print": "#a5860f",
             "no": "#ff86a5", "blue": "#8aa9ff"},
}


def _num(v: float) -> str:
    return f"{v:.1f}".removesuffix(".0")


class Svg:
    def __init__(self, height: int, theme: str, title: str):
        self.c, self.h, self.title = THEMES[theme], height, title
        self.parts = [f'<rect width="{WIDTH}" height="{height}" fill="{self.c["bg"]}"/>']

    def text(self, x, y, s, size=13.0, color="ink", weight=400, anchor="start", serif=False):
        family = f' font-family="{SERIF}"' if serif else ""
        self.parts.append(f'<text x="{_num(x)}" y="{_num(y)}" fill="{self.c[color]}" font-size="{size}" '
                          f'font-weight="{weight}" text-anchor="{anchor}"{family}>{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke=None):
        line = f' stroke="{self.c[stroke]}" stroke-width="1.2"' if stroke else ""
        self.parts.append(f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}" '
                          f'fill="{self.c[fill]}"{line}/>')

    def line(self, *points, color="soft", width=1.6, dashed=False, arrow=False):
        d = "M" + "L".join(f"{_num(x)} {_num(y)}" for x, y in points)
        dash = ' stroke-dasharray="4 4"' if dashed else ""
        head = f' marker-end="url(#{color})"' if arrow else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{self.c[color]}" stroke-width="{width}"{dash}{head}/>')

    def cite(self, x, y, n):
        """A citation number, drawn like the buttons in the browser UI. ``y`` is the text baseline."""
        self.rect(x, y - 15, 18, 19, "mark")
        self.text(x + 9, y - 1, str(n), 13, "on_mark", 700, "middle")

    def step(self, x, y, w, title, *lines, color="ink"):
        self.rect(x, y, w, 4, color)
        self.text(x, y + 26, title, 15, weight=700, color=color)
        for i, line in enumerate(lines, 1):
            self.text(x, y + 26 + 18 * i, line, 13, "soft")

    def render(self) -> str:
        heads = "".join(f'<marker id="{k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" '
                        f'orient="auto"><path d="M0 0L8 4L0 8z" fill="{self.c[k]}"/></marker>' for k in ("soft", "ink"))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.h}" width="{WIDTH}" '
                f'height="{self.h}" role="img" font-family="{SANS}"><title>{escape(self.title)}</title>'
                f'<defs>{heads}</defs>' + "".join(self.parts) + "</svg>\n")


# ---- data ---------------------------------------------------------------------------
def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _refused(per_question: list[dict], signal: str, threshold: float) -> tuple[int, int]:
    scores = [q[signal] for q in per_question if not q["answerable"]]
    return sum(s < threshold for s in scores), len(scores)


def results_data() -> dict:
    modes = _load("ablation_2026-11-16.json")["modes"]
    leaks = _load("acl_eval_2026-12-08.json")["leakage"].values()
    cal, hard = _load("abstain_calibration.json"), _load("abstain_eval_2026-12-19_before_test.json")
    names = [("Keyword search", "sparse"), ("Vector search", "dense"), ("Both", "hybrid"),
             ("Both + reranker", "hybrid_rerank")]
    return {
        "search": [(n, modes[m]["recall@10"], modes[m]["latency_p50_ms"],
                    sorted((q["recall@10"] for q in modes[m]["per_question"]), reverse=True)) for n, m in names],
        "leaks": (sum(m["unfiltered_unauthorized_hits"] for m in leaks), sum(m["unauthorized_hits"] for m in leaks)),
        "leaks_of": sum(m["hits"] for m in leaks),
        "refused": [
            ("Far off topic", "by vector similarity",
             *_refused(cal["per_question"], "dense_max", cal["dense"]["threshold_low"])),
            ("Far off topic", "by the reranker",
             *_refused(cal["per_question"], "rerank_max", cal["rerank"]["threshold_low"])),
            ("Close to the topic", "by the reranker",
             *_refused(hard["per_question"], "rerank_max", hard["threshold_low"]))],
    }


# ---- measured ---------------------------------------------------------------------------
def found(theme: str) -> str:
    """One small page per question, filled as far as its evidence was found."""
    rows = results_data()["search"]
    n = len(rows[0][3])
    g = Svg(330, theme, "How much of the evidence each kind of search finds in its top ten, question by question")
    g.text(16, 30, "How much of the evidence is in the top ten", 20, weight=700, serif=True)
    g.text(16, 52, f"One page per question, {n} in all. The yellow part is the share of its evidence that was found.", 13, "soft")
    left, step, w, h = 142, 11.4, 9, 34
    g.text(706, 80, "on average", 12.5, "soft", anchor="end")
    g.text(804, 80, "median time", 12.5, "soft", anchor="end")
    for i, (name, recall, ms, shares) in enumerate(rows):
        y, best = 92 + i * 59, i == len(rows) - 1
        g.text(16, y + 22, name, 14, weight=700 if best else 400)
        for k, share in enumerate(shares):
            x = left + k * step
            g.rect(x, y, w, h, "print")
            if share:
                g.rect(x, y + h * (1 - share), w, h * share, "mark")
        g.text(706, y + 24, f"{recall:.1%}", 18, weight=700, anchor="end")
        g.text(804, y + 24, f"{ms:,.0f} ms", 14, "soft", anchor="end")
    return g.render()


def permissions(theme: str) -> str:
    """Two people, one question; then every search result of the permission test."""
    d = results_data()
    off, on = d["leaks"]
    assert on == 0, "this figure says that nothing leaked"
    g = Svg(352, theme, "Two people ask the same question and see different documents. In the test, no forbidden result came back.")
    g.text(16, 30, "What is the L5 salary band?", 20, weight=700, serif=True)
    for x, who, group, allowed in ((16, "alice", "engineering", False), (212, "carol", "finance", True)):
        g.text(x, 62, who, 15, weight=700)
        g.text(x + 44, 62, group, 13, "soft")
        g.rect(x, 76, 172, 216, "desk")
        g.rect(x + 20, 92, 132, 184, "page", "line")
        for i, w in enumerate((62, 100, 92, 100, 78, 100, 96, 100, 54)):
            hit = allowed and i in (4, 5)
            if hit:
                g.rect(x + 34, 107 + i * 18, w + 4, 14, "mark")
            g.rect(x + 36, 110 + i * 18, w, 8 if allowed else 11, "mark_print" if hit else "print" if allowed else "no")
        g.text(x, 316, "gets the answer, with its source" if allowed else "gets no answer, and is not", 13)
        if not allowed:
            g.text(x, 334, "told that the file exists", 13)
    per, cols, size, pitch = 20, 24, 6.6, 8.2
    total, black = round(d["leaks_of"] / per), round(off / per)
    for x, title, n in ((432, "Filter off", black), (628, "Filter on", 0)):
        g.text(x, 62, title, 15, weight=700)
        # Scattered in a fixed order: which result was which does not matter here, only how many.
        dark = set(sorted(range(total), key=lambda i: hashlib.sha256(str(i).encode()).digest())[:n])
        for i in range(total):
            g.rect(x + i % cols * pitch * 0.9, 76 + i // cols * pitch * 1.5, size, size * 1.6, "no" if i in dark else "print")
        g.text(x, 316, f"{off if n else on:,} of {d['leaks_of']:,} results", 14, weight=700)
        g.text(x, 334, "were not theirs to read", 13, "soft")
    g.text(804, 30, f"The test: 6 people, 34 questions, 4 kinds of search. A square is {per} results.", 12.5, "soft", anchor="end")
    return g.render()


def refusals(theme: str) -> str:
    rows = results_data()["refused"]
    g = Svg(226, theme, "How many unanswerable questions are refused before the language model is called")
    g.text(16, 30, "Questions the documents cannot answer", 20, weight=700, serif=True)
    g.rect(16, 46, 22, 9, "no")
    g.text(44, 55, "refused", 13, "soft")
    g.rect(108, 46, 22, 9, "bg", "soft")
    g.text(136, 55, "let through to the language model", 13, "soft")
    for i, (kind, how, k, total) in enumerate(rows):
        y = 80 + i * 50
        g.text(16, y + 12, kind, 14, weight=700)
        g.text(16, y + 30, how, 13, "soft")
        for j in range(total):
            g.rect(176 + j * 28, y + 4, 22, 24, "no" if j < k else "bg", None if j < k else "soft")
        g.text(804, y + 22, f"{k} of {total}", 16, weight=700, anchor="end")
    return g.render()


# ---- drawings ----------------------------------------------------------------------------
def cited(theme: str) -> str:
    """A sentence from a real answer (the wording varies between runs), next to a sketch of the page it cites."""
    g = Svg(330, theme, "An answer about Self-RAG. Its citation leads to the passage on page 6 of the paper.")
    g.text(16, 46, "How does Self-RAG decide", 27, weight=700, serif=True)
    g.text(16, 80, "when to retrieve?", 27, weight=700, serif=True)
    lines = ["If the probability of generating the", "\u201cRetrieve = Yes\u201d token exceeds a designated",
             "threshold, retrieval is activated"]
    for i, line in enumerate(lines):
        g.text(16, 130 + i * 29, line, 19, serif=True)
    cx = 300
    g.cite(cx, 188, 3)
    g.text(16, 250, "Click the number, and the paper opens on the page", 14, "soft")
    g.text(16, 271, "it came from, with the passage marked.", 14, "soft")
    dx, px = 490, 540
    g.rect(dx, 0, WIDTH - dx, 330, "desk")
    g.rect(px, 24, 230, 306, "page", "line")
    y = 50
    for i, w in enumerate((112, 0, 182, 176, 182, 90, 0, 182, 178, 182, 170, 130, 0, 182, 174, 182, 110)):
        if w:
            if 7 <= i <= 11:
                g.rect(px + 21, y - 4, w + 6, 15.5, "mark")
            g.rect(px + 24, y, w, 7 if i else 9, "mark_print" if 7 <= i <= 11 else "print" if i else "soft")
        y += 15.5 if w else 10
    g.text(px + 206, 318, "6", 13, "soft", anchor="end", serif=True)
    g.line((cx + 19, 182), (px + 18, 182), color="ink", arrow=True)
    return g.render()


def ask(theme: str) -> str:
    g = Svg(356, theme, "Answering a question: filtered search, a second permission check, reranking, then an answer or a refusal")
    g.rect(16, 14, 22, 4, "blue")
    g.text(46, 21, "permissions are checked here", 13, "soft")
    y = 78
    g.step(16, y, 130, "Question", "and who is asking")
    g.step(206, y - 34, 190, "Keyword search", "only what they may read", color="blue")
    g.step(206, y + 40, 190, "Vector search", "only what they may read", color="blue")
    g.step(456, y, 130, "Merge", "both rankings")
    g.step(640, y, 164, "Check again", "in SQLite, when the", "text is loaded", color="blue")
    m = y + 2
    g.line((150, m), (176, m), (176, y - 32), (202, y - 32), arrow=True)
    g.line((176, m), (176, y + 42), (202, y + 42), arrow=True)
    g.line((400, y - 32), (426, y - 32), (426, m), (452, m), arrow=True)
    g.line((400, y + 42), (426, y + 42), (426, m))
    g.line((590, m), (636, m), arrow=True)
    y = 226
    m = y + 2
    g.line((804, 80), (812, 80), (812, 192), (80, 192), (80, y - 4), arrow=True)
    g.step(16, y, 124, "Rerank", "the top 30 by a", "cross-encoder")
    g.step(184, y, 120, "Enough", "evidence?")
    g.step(348, y, 130, "Write", "the LLM sees at", "most 5 passages")
    g.step(522, y, 118, "Check", "drop citations it", "was not given")
    g.rect(684, y - 8, 120, 58, "mark")
    g.text(696, y + 16, "Answer", 15, "on_mark", 700)
    g.text(696, y + 36, "section and page", 13, "on_mark")
    for a, b in ((144, 180), (308, 344), (482, 518), (644, 680)):
        g.line((a, m), (b, m), arrow=True)
    g.text(326, m - 9, "yes", 12.5, "soft", anchor="middle")
    g.line((196, y + 54), (196, 322), (212, 322), arrow=True)
    g.text(204, 298, "no", 12.5, "soft")
    g.rect(216, 308, 262, 28, "no")
    g.text(347, 327, "Refuse, and never call the LLM", 13.5, "on_mark", 700, "middle")
    return g.render()


def ingest(theme: str) -> str:
    g = Svg(268, theme, "Adding a document: skip it if unchanged, split it, embed the new chunks, then publish the version")
    xs, w, y = [16, 180, 344, 508, 672], 132, 20
    steps = [("Document", "PDF, Markdown,", "text, meeting, chat"), ("Changed?", "compare the hash", "of the file"),
             ("Split", "by section, about", "500 tokens each"), ("Embed", "only chunks whose", "text changed"),
             ("Publish", "switch readers to", "the new version")]
    for x, s in zip(xs, steps):
        g.step(x, y, w, *s)
    for a, b in zip(xs, xs[1:]):
        g.line((a + w + 4, y + 2), (b - 4, y + 2), arrow=True)
    low = 158
    g.line((190, y + 72), (190, low + 6), arrow=True)
    g.text(198, 128, "no", 12.5, "soft")
    g.text(180, low + 26, "Skip it", 15, weight=700)
    for x, name, a, b in ((344, "SQLite", "text, permissions, versions:", "the source of truth"),
                          (596, "Qdrant", "vectors, with a copy", "of the permissions")):
        g.rect(x, low, 208, 74, "desk")
        g.text(x + 14, low + 24, name, 15, weight=700)
        g.text(x + 14, low + 43, a, 13, "soft")
        g.text(x + 14, low + 61, b, 13, "soft")
    g.line((354, y + 72), (354, low - 4), arrow=True)
    g.line((612, y + 72), (612, low - 4), arrow=True)
    g.line((682, y + 72), (682, 122), (530, 122), (530, low - 4), arrow=True)
    g.line((592, low + 37), (556, low + 37), dashed=True, arrow=True)
    g.text(344, 256, "scirag reconcile finds and repairs differences between the two", 13, "soft")
    return g.render()


FIGURES = {"cited": cited, "found": found, "permissions": permissions, "refusals": refusals,
           "ask": ask, "ingest": ingest}


def main(argv: list[str] | None = None) -> int:
    check, stale = "--check" in (sys.argv[1:] if argv is None else argv), []
    for name, draw in FIGURES.items():
        for theme in THEMES:
            path, svg = Path(OUT / f"{name}-{theme}.svg"), draw(theme)
            if not check:
                path.write_text(svg, encoding="utf-8", newline="\n")
            elif not path.exists() or path.read_text(encoding="utf-8") != svg:
                stale.append(path.name)
    if stale:
        print(f"out of date: {', '.join(stale)}; run python -m scirag.eval.figures")
        return 1
    print(f"{2 * len(FIGURES)} figures {'up to date' if check else 'written'} in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
