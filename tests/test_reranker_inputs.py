"""What the reranker reads for one chunk, and how scores of split chunks are combined."""

import pytest

from scirag import runtime
from scirag.chunk.models import Hit
from scirag.retrieval import modes
from scirag.retrieval.reranker import passage_inputs, score_hits, split_halves

LONG = " ".join(f"w{i}" for i in range(401))


class Recorder:
    """Scores 1.0 for texts containing ``needle``, else 0.1."""

    def __init__(self, needle: str = ""):
        self.needle, self.seen = needle, []

    def score(self, query, texts):
        self.seen.append(list(texts))
        return [1.0 if self.needle and self.needle in t.split() else 0.1 for t in texts]


def _hit(cid: str, text: str) -> Hit:
    return Hit(chunk_id=cid, paper_id="p", title="Title", section="Method", text=text)


def test_halves_cover_every_word_and_overlap():
    a, b = (h.split() for h in split_halves(LONG))
    assert len(set(a) & set(b)) == 40
    assert set(a) | set(b) == set(LONG.split())
    assert a[0] == "w0" and b[-1] == "w400"
    assert split_halves("short text") == ["short text"]


def test_context_header_is_on_every_part():
    parts = passage_inputs("Title", "Method", LONG, add_context=True, split_long=True)
    assert len(parts) == 2 and all(p.startswith("Title\nMethod\n") for p in parts)
    assert passage_inputs("Title", "Method", LONG, add_context=False, split_long=False) == [LONG]


@pytest.mark.parametrize("needle", ["w3", "w400"])
def test_a_match_in_either_half_decides_the_score(needle):
    rr = Recorder(needle)
    hits = [_hit("a", "short"), _hit("b", LONG), _hit("c", "also short")]
    assert score_hits(rr, "q", hits, add_context=True, split_long=True) == [0.1, 1.0, 0.1]
    assert len(rr.seen) == 1 and len(rr.seen[0]) == 4  # one model call, four inputs


def test_search_uses_the_settings(corpus, settings, monkeypatch):
    rr = Recorder()
    monkeypatch.setattr(runtime, "reranker", lambda: rr)
    modes.search("what do reflection tokens do", top_k=3)
    settings.reranker.add_context = False
    res = modes.search("what do reflection tokens do", top_k=3)
    with_context, without = rr.seen
    assert all(t.count("\n") >= 2 for t in with_context)
    assert res.hits and set(without) == {t.split("\n", 2)[2] for t in with_context}
