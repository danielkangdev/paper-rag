"""Golden set format and the evidence-matching rule.

Each question is labelled with (paper, verbatim quote) pairs instead of chunk
ids, so the labels survive any change to chunking parameters:

    {"qid": "g001", "question": "...", "answerable": true,
     "evidence": [{"paper_id": "arxiv:2310.11511", "quote": "reflection tokens"}]}

A retrieved chunk hits an evidence item when it belongs to that paper and its
normalized text contains the normalized quote (lowercase, whitespace collapsed,
end-of-line hyphenation removed).

``golden.jsonl`` is the original 60-question set. ``golden_drafted.jsonl`` is a larger
machine-drafted set (see docs/EVAL_SET.md) whose items also carry a dev/test ``split``, a
``provenance`` note and, where a paper repeats a fact, ``alternatives`` to the main quote.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, Field

from ..config import PROJECT_ROOT

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden.jsonl"
DRAFTED_PATH = PROJECT_ROOT / "eval" / "golden_drafted.jsonl"

_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_WS_RE = re.compile(r"\s+")


class Quote(BaseModel):
    paper_id: str
    quote: str


class Evidence(Quote):
    # Other passages that state the same fact. Retrieving any one of them counts as a hit.
    alternatives: list[Quote] = Field(default_factory=list)

    def quotes(self) -> list[Quote]:
        return [Quote(paper_id=self.paper_id, quote=self.quote), *self.alternatives]


class GoldenItem(BaseModel):
    qid: str
    question: str
    answerable: bool
    evidence: list[Evidence] = Field(default_factory=list)
    gold_answer: str | None = None
    category: str | None = None
    split: str | None = None  # dev | test (drafted set only)
    provenance: str | None = None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = text.replace("­", "")  # soft hyphen
    return _WS_RE.sub(" ", text).strip().lower()


def chunk_hits(paper_id: str, text: str, ev: Evidence) -> bool:
    return evidence_hit_vector(paper_id, text, [ev])[0]


def evidence_hit_vector(paper_id: str, text: str, evidence: list[Evidence]) -> list[bool]:
    norm = normalize(text)
    return [any(paper_id == q.paper_id and normalize(q.quote) in norm for q in e.quotes()) for e in evidence]


def load_golden(path: str | Path = GOLDEN_PATH, split: str | None = None) -> list[GoldenItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(GoldenItem.model_validate(json.loads(line)))
    return [it for it in items if split is None or it.split == split]


def save_golden(items: list[GoldenItem], path: str | Path = GOLDEN_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            d = it.model_dump(exclude_none=True)
            for e in d["evidence"]:
                if not e["alternatives"]:
                    del e["alternatives"]
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
