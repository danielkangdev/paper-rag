"""The keyword query must match text the way FTS5 tokenized it when it was indexed."""

import pytest

from scirag import runtime
from scirag.chunk.models import Chunk, Paper
from scirag.retrieval import sparse

PASSAGES = {
    "versions": "We compare GPT-3.5 with Llama 2 on long-form answers.",
    "metrics": "The table lists precision and then recall for each system.",
    "cutoff": "Reranking raises MRR@10 on the dev set.",
    "other": "Dense passages are embedded once and stored.",
}


@pytest.fixture
def passages(settings):
    paper = Paper(paper_id="p", title="Notes")
    chunks = [Chunk(chunk_id=cid, paper_id="p", section="Body", section_idx=0, page=1, chunk_index=i,
                    text=text, title="Notes") for i, (cid, text) in enumerate(PASSAGES.items())]
    store = runtime.sqlite_store()
    store.begin_version(paper, 1, None, [], chunks, acl=["public"])
    store.activate("p", 1)


@pytest.mark.parametrize("query, expected", [
    ("GPT-3.5", ["versions"]),
    ("precision/recall", ["metrics"]),
    ("recall,precision", ["metrics"]),
    ("MRR@10", ["cutoff"]),
])
def test_punctuation_inside_a_word_still_matches(passages, query, expected):
    hits, flags = sparse.search(query, 10)
    assert [cid for cid, _ in hits] == expected
    assert flags == []


@pytest.mark.parametrize("query, match", [
    ("What is the top-k value?", '"top-k" OR "value"'),
    ("Self-RAG's (reflection) tokens.", '"Self-RAGs" OR "reflection" OR "tokens"'),
    ('say "hello"', '"say" OR "hello"'),
    ("... / -- ?", ""),
])
def test_other_queries_are_unchanged(query, match):
    assert sparse.build_match_query(query) == match
