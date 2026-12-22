"""README figures as SVG, in a light and a dark version.

    python -m scirag.eval.figures

The results figure reads eval/results/*.json, so no value in it is typed by hand. The two
diagrams are drawn here as well, to keep one look and to stay readable at GitHub's width.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from ..config import PROJECT_ROOT
from .report import RESULTS_DIR

OUT = PROJECT_ROOT / "docs" / "img"
WIDTH = 820  # GitHub shows a README about this wide, so text keeps its size
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "soft": "#5b6470", "line": "#d5d9de", "track": "#eef1f4",
              "main": "#257de0", "pale": "#9dc8f7", "box": "#f6f8fa", "store": "#e8f2fd", "guard": "#fdf3d8",
              "guard_line": "#c99a1d", "stop": "#fbeae9", "stop_line": "#b3403a"},
    "dark": {"bg": "#0d1117", "ink": "#f0f3f6", "soft": "#a3abb5", "line": "#3d444d", "track": "#1c232c",
             "main": "#4a9bf5", "pale": "#2b5788", "box": "#161b22", "store": "#13263c", "guard": "#2f270f",
             "guard_line": "#c99a1d", "stop": "#35191a", "stop_line": "#e0736c"},
}


class Svg:
    def __init__(self, height: int, theme: str, title: str):
        self.c, self.h, self.title = THEMES[theme], height, title
        self.parts = [f'<rect width="{WIDTH}" height="{height}" fill="{self.c["bg"]}"/>']

    def text(self, x, y, s, size=13, color="ink", weight=400, anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{self.c[color]}" font-size="{size}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke=None, r=8.0):
        line = f' stroke="{self.c[stroke]}" stroke-width="1.3"' if stroke else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w:.1f}" height="{h}" rx="{r}" fill="{self.c[fill]}"{line}/>')

    def box(self, x, y, w, h, title, *lines, fill="box", stroke="line"):
        self.rect(x, y, w, h, fill, stroke)
        top = y + h / 2 - 8.5 * len(lines) + 5
        self.text(x + w / 2, top, title, 14, weight=600, anchor="middle")
        for i, line in enumerate(lines, 1):
            self.text(x + w / 2, top + 17 * i + 1, line, 12.5, "soft", anchor="middle")

    def arrow(self, *points, dashed=False):
        d = "M" + "L".join(f"{x} {y}" for x, y in points)
        dash = ' stroke-dasharray="4 4"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{self.c["soft"]}" stroke-width="1.6"{dash} '
                          'marker-end="url(#a)"/>')

    def render(self) -> str:
        head = (f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
                f'orient="auto"><path d="M0 0L8 4L0 8z" fill="{self.c["soft"]}"/></marker></defs>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.h}" width="{WIDTH}" '
                f'height="{self.h}" role="img" font-family="{FONT}"><title>{escape(self.title)}</title>'
                + head + "".join(self.parts) + "</svg>\n")


# ---- results ------------------------------------------------------------------------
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
        "recall": [(n, modes[m]["recall@10"]) for n, m in names],
        "latency": [(n, modes[m]["latency_p50_ms"]) for n, m in names],
        "leaks": [("Filter off", sum(m["unfiltered_unauthorized_hits"] for m in leaks)),
                  ("Filter on", sum(m["unauthorized_hits"] for m in leaks))],
        "leaks_of": sum(m["hits"] for m in leaks),
        "refused": [
            ("First set, similarity", *_refused(cal["per_question"], "dense_max", cal["dense"]["threshold_low"])),
            ("First set, reranker", *_refused(cal["per_question"], "rerank_max", cal["rerank"]["threshold_low"])),
            ("Harder set, reranker", *_refused(hard["per_question"], "rerank_max", hard["threshold_low"]))],
    }


def results(theme: str) -> str:
    d = results_data()
    g = Svg(376, theme, "Measured results: search quality, search time, permissions and refusals")

    def panel(x, y, title, note, rows, label_w, bar_w):
        """rows: (name, share of the full bar, value label, highlighted)"""
        g.text(x, y, title, 15, weight=600)
        g.text(x, y + 19, note, 12.5, "soft")
        for i, (name, share, value, strong) in enumerate(rows):
            top = y + 34 + i * 27
            g.text(x + label_w - 8, top + 14, name, 13, "ink" if strong else "soft", 600 if strong else 400, "end")
            g.rect(x + label_w, top, bar_w, 19, "track", r=4)
            if share:
                g.rect(x + label_w, top, max(3, bar_w * share), 19, "main" if strong else "pale", r=min(4, bar_w * share / 2))
            g.text(x + label_w + bar_w + 8, top + 14, value, 13, weight=600)

    slow = max(v for _, v in d["latency"])
    leak_max = max(v for _, v in d["leaks"])
    last = len(d["recall"]) - 1
    panel(16, 30, "Evidence found in the top ten", "Higher is better. 44 questions, 31 papers",
          [(n, v, f"{v:.1%}", i == last) for i, (n, v) in enumerate(d["recall"])], 118, 190)
    panel(428, 30, "Median search time", "Lower is better. Laptop CPU",
          [(n, v / slow, f"{v:,.0f} ms", i == last) for i, (n, v) in enumerate(d["latency"])], 118, 180)
    panel(16, 226, "Search results the person may not read", f"Lower is better. Out of {d['leaks_of']:,} results",
          [(n, v / leak_max, f"{v:,}", i == 1) for i, (n, v) in enumerate(d["leaks"])], 118, 190)
    panel(428, 226, "Unanswerable questions refused", "Higher is better. Before the LLM is called",
          [(n, k / total, f"{k} of {total}", i > 0) for i, (n, k, total) in enumerate(d["refused"])], 150, 148)
    return g.render()


# ---- diagrams -------------------------------------------------------------------------
def ingest(theme: str) -> str:
    g = Svg(282, theme, "Adding a document: skip it if unchanged, split it, embed the new chunks, then publish the version")
    xs, w, y, h = [16, 178, 340, 502, 664], 140, 20, 82
    steps = [("Document", "PDF, Markdown,", "text, meeting, chat"), ("Changed?", "compare the hash", "of the file"),
             ("Split", "by section,", "about 500 tokens"), ("Embed", "only chunks whose", "text changed"),
             ("Publish", "switch readers to", "the new version")]
    for x, s in zip(xs, steps):
        g.box(x, y, w, h, *s)
    for a, b in zip(xs, xs[1:]):
        g.arrow((a + w + 1, y + h / 2), (b - 2, y + h / 2))
    low, lh = 172, 76
    g.box(178, low, w, lh, "Skip", "nothing to do", fill="box")
    g.arrow((248, y + h + 1), (248, low - 2))
    g.text(256, 142, "no", 12.5, "soft")
    g.box(340, low, 214, lh, "SQLite", "text, permissions, versions;", "the source of truth", fill="store", stroke="main")
    g.box(590, low, 214, lh, "Qdrant", "vectors, with a copy", "of the permissions", fill="store", stroke="main")
    g.arrow((410, y + h + 1), (410, low - 2))
    g.arrow((602, y + h + 1), (602, low - 2))
    g.arrow((734, y + h + 1), (734, 132), (528, 132), (528, low - 2))
    g.arrow((555, low + lh / 2), (588, low + lh / 2), dashed=True)
    g.text(572, 264, "scirag reconcile repairs differences", 12.5, "soft", anchor="middle")
    return g.render()


def ask(theme: str) -> str:
    g = Svg(344, theme, "Answering a question: filtered search, a second permission check, reranking, then an answer or a refusal")
    guard = {"fill": "guard", "stroke": "guard_line"}
    g.box(16, 56, 150, 78, "Question", "and who is asking")
    g.box(212, 16, 196, 72, "Keyword search", "SQLite, only documents", "this person may read", **guard)
    g.box(212, 102, 196, 72, "Vector search", "Qdrant, only documents", "this person may read", **guard)
    g.box(454, 56, 130, 78, "Merge", "both rankings", "into one (RRF)")
    g.box(630, 56, 174, 78, "Check again", "load the text and test", "permissions in SQLite", **guard)
    g.arrow((167, 95), (189, 95), (189, 52), (210, 52))
    g.arrow((167, 95), (189, 95), (189, 138), (210, 138))
    g.arrow((409, 52), (431, 52), (431, 95), (452, 95))
    g.arrow((409, 138), (431, 138), (431, 95), (452, 95))
    g.arrow((585, 95), (628, 95))
    y, h = 212, 78
    g.arrow((717, 135), (717, 192), (81, 192), (81, y - 2))
    g.box(16, y, 130, h, "Rerank", "a cross-encoder", "scores the top 30")
    g.box(180, y, 130, h, "Enough", "evidence?")
    g.box(344, y, 140, h, "Write", "the LLM gets at", "most 5 passages")
    g.box(518, y, 130, h, "Check", "drop citations it", "was not given")
    g.box(682, y, 122, h, "Answer", "with section", "and page", fill="store", stroke="main")
    for a, b in ((146, 180), (310, 344), (484, 518), (648, 682)):
        g.arrow((a + 1, y + h / 2), (b - 2, y + h / 2))
    g.text(327, y + h / 2 - 9, "yes", 12.5, "soft", anchor="middle")
    g.arrow((245, y + h + 1), (245, 312), (342, 312))
    g.text(253, 306, "no", 12.5, "soft")
    g.rect(344, 298, 300, 28, "stop", "stop_line")
    g.text(494, 317, "Refuse, without calling the LLM", 13, weight=600, anchor="middle")
    return g.render()


FIGURES = {"results": results, "ingest": ingest, "ask": ask}


def main() -> int:
    for name, draw in FIGURES.items():
        for theme in THEMES:
            Path(OUT / f"{name}-{theme}.svg").write_text(draw(theme), encoding="utf-8", newline="\n")
    print(f"wrote {2 * len(FIGURES)} figures to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
