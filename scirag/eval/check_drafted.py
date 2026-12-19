"""Automatic checks for the machine-drafted question set.

    python -m scirag.eval.check_drafted [--path eval/golden_drafted.jsonl]

Fails (exit 1) if any evidence quote is not verbatim in the parsed text of the paper it
names, if a quote is cut by a chunk boundary (no single chunk contains it), or if an item
lacks a split or provenance, repeats an id, or repeats a question of the original set.

This proves that the evidence exists. It does not prove that the question is natural, that
the reference answer is complete, or that every passage holding the answer was labelled.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable

from .dataset import DRAFTED_PATH, GOLDEN_PATH, GoldenItem, load_golden, normalize


def check_structure(items: list[GoldenItem], original: Iterable[GoldenItem] = ()) -> list[str]:
    errors = []
    taken = {normalize(it.question) for it in original}
    ids: set[str] = set()
    for it in items:
        if it.qid in ids:
            errors.append(f"{it.qid}: duplicate id")
        ids.add(it.qid)
        if normalize(it.question) in taken:
            errors.append(f"{it.qid}: duplicate question")
        taken.add(normalize(it.question))
        if it.split not in ("dev", "test"):
            errors.append(f"{it.qid}: split must be dev or test")
        if not it.provenance:
            errors.append(f"{it.qid}: no provenance")
        if it.answerable != bool(it.evidence):
            errors.append(f"{it.qid}: answerable={it.answerable} with {len(it.evidence)} evidence items")
    return errors


def check_quotes(items: list[GoldenItem], papers: dict[str, str], chunks: dict[str, list[str]]) -> list[str]:
    """``papers`` maps paper id -> full parsed text, ``chunks`` -> that paper's chunk texts."""
    full = {p: normalize(t) for p, t in papers.items()}
    parts = {p: [normalize(t) for t in ts] for p, ts in chunks.items()}
    errors = []
    for it in items:
        for q in (q for e in it.evidence for q in e.quotes()):
            nq = normalize(q.quote)
            if q.paper_id not in full:
                errors.append(f"{it.qid}: unknown paper {q.paper_id}")
            elif not nq or nq not in full[q.paper_id]:
                errors.append(f"{it.qid}: not verbatim in {q.paper_id}: {q.quote!r}")
            elif not any(nq in c for c in parts.get(q.paper_id, [])):
                errors.append(f"{it.qid}: no single chunk of {q.paper_id} contains {q.quote!r}")
    return errors


def load_corpus() -> tuple[dict[str, str], dict[str, list[str]]]:
    from .. import runtime

    papers: dict[str, str] = {}
    chunks: dict[str, list[str]] = defaultdict(list)
    with runtime.sqlite_store().connect() as conn:
        for pid, text in conn.execute(
                "SELECT s.paper_id, s.text FROM section s JOIN paper p "
                "ON p.paper_id = s.paper_id AND p.version = s.version ORDER BY s.paper_id, s.idx"):
            papers[pid] = papers.get(pid, "") + "\n" + text
        for pid, text in conn.execute(
                "SELECT c.paper_id, c.text FROM chunk c JOIN paper p "
                "ON p.paper_id = c.paper_id AND p.version = c.version"):
            chunks[pid].append(text)
    return papers, chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(DRAFTED_PATH))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    items = load_golden(args.path)
    errors = check_structure(items, load_golden(GOLDEN_PATH)) + check_quotes(items, *load_corpus())
    answerable = [it for it in items if it.answerable]
    quotes = [q for it in answerable for e in it.evidence for q in e.quotes()]
    print(f"{len(answerable)} answerable, {len(items) - len(answerable)} unanswerable, "
          f"{sum(len(it.evidence) for it in answerable)} evidence items, {len(quotes)} quotes, "
          f"{len({q.paper_id for q in quotes})} papers")
    print("split:", dict(Counter((it.split, 'answerable' if it.answerable else 'unanswerable') for it in items)))
    print("types:", dict(Counter(it.category for it in items)))
    for e in errors:
        print("ERROR", e)
    print("OK" if not errors else f"{len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
