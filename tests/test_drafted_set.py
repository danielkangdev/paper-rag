"""The drafted question set: structure of the shipped file, and the checker itself."""

from collections import Counter

from scirag.eval.check_drafted import check_quotes, check_structure
from scirag.eval.dataset import DRAFTED_PATH, GOLDEN_PATH, Evidence, GoldenItem, load_golden


def _item(**kw):
    base = {"qid": "d1", "question": "q?", "answerable": True, "split": "dev", "provenance": "machine-drafted",
            "evidence": [Evidence(paper_id="p", quote="reflection tokens")]}
    return GoldenItem(**{**base, **kw})


def test_shipped_file_is_well_formed():
    items = load_golden(DRAFTED_PATH)
    assert check_structure(items, load_golden(GOLDEN_PATH)) == []
    assert all("machine-drafted" in it.provenance and "not human-reviewed" in it.provenance for it in items)
    n = Counter((it.split, it.answerable) for it in items)
    assert n == {("dev", True): 54, ("test", True): 81, ("dev", False): 13, ("test", False): 19}
    assert len(load_golden(DRAFTED_PATH, "test")) == 100


def test_structure_errors_are_reported():
    items = [_item(), _item(), _item(qid="d3", question="other?", split=None, provenance=None, evidence=[])]
    errors = "\n".join(check_structure(items))
    for msg in ("duplicate id", "duplicate question", "split must be", "no provenance", "0 evidence items"):
        assert msg in errors


def test_quotes_must_be_verbatim_and_fit_one_chunk():
    papers = {"p": "The model emits reflection\ntokens often."}
    assert check_quotes([_item()], papers, {"p": ["The model emits reflection tokens often."]}) == []
    assert "no single chunk" in check_quotes([_item()], papers, {"p": ["emits reflection", "tokens often."]})[0]
    bad = _item(evidence=[Evidence(paper_id="p", quote="reflective tokens")])
    assert "not verbatim" in check_quotes([bad], papers, {"p": []})[0]
    assert "unknown paper" in check_quotes([_item()], {}, {})[0]
