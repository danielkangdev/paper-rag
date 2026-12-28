"""Sparse retrieval with SQLite FTS5 (porter stemming, bm25 ranking).

The user query is turned into an OR of quoted terms. If FTS5 still rejects it,
the query is reduced to plain ASCII alphanumeric barewords and retried once;
if that fails too, sparse returns ``[]`` and hybrid continues dense-only.
The MATCH query joins the registry, so only readable, authorized chunks are ranked.
"""

from __future__ import annotations

import logging
import re

from .. import runtime

log = logging.getLogger("scirag.sparse")

_STOPWORDS = frozenset(
    "a an and are as at be by can could did do does for from how in into is it its of on or "
    "should that the their this to was were what when where which who why with would".split()
)
_SEPARATOR_RE = re.compile(r"[\s/\\,;:|()\[\]{}<>=+&!?–—…]+")
_FTS_KEYWORDS = frozenset({"and", "or", "not", "near"})


def build_match_query(query: str) -> str:
    """OR of quoted terms, split so that FTS5 sees the same tokens as in the indexed text.

    ``.``, ``@`` and ``-`` stay inside a term: FTS5 reads "GPT-3.5" as the phrase
    ``gpt 3 5``, which is how the passage was indexed. Separators such as ``/`` and
    ``,`` start a new term. Deleting them instead would give "GPT-35" and
    "precisionrecall", which match nothing.
    """
    terms = []
    for raw in _SEPARATOR_RE.split(query):
        term = re.sub(r"[^\w\-.@]", "", raw).strip("-_.@")
        if term and term.lower() not in _STOPWORDS:
            terms.append('"' + term.replace('"', "") + '"')
    return " OR ".join(dict.fromkeys(terms))


def sanitize_query(query: str) -> str:
    """Strict fallback: lowercase ASCII alphanumeric barewords only."""
    terms = [
        t for t in re.findall(r"[a-z0-9]+", query.lower())
        if len(t) > 1 and t not in _STOPWORDS and t not in _FTS_KEYWORDS
    ]
    return " OR ".join(dict.fromkeys(terms))


def search(query: str, top_k: int,
           principals: frozenset[str] | None = frozenset({"public"})) -> tuple[list[tuple[str, float]], list[str]]:
    store = runtime.sqlite_store()
    q = build_match_query(query)
    if q:
        try:
            return store.fts_match(q, top_k, principals), []
        except Exception as exc:
            log.warning("FTS5 query failed (%s); retrying with sanitized query", exc)
    flags = ["sparse_query_retried"] if q else []
    q2 = sanitize_query(query)
    if not q2:
        return [], flags
    try:
        return store.fts_match(q2, top_k, principals), flags
    except Exception as exc:
        log.warning("FTS5 unavailable: %s", exc)
        return [], [*flags, "sparse_unavailable"]
