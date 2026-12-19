"""Paired comparison of two result files."""

import pytest

from scirag.eval.compare_runs import METRICS, compare


def _run(values: dict[str, float]) -> dict:
    per_q = [{"qid": q, **{m: v for m in METRICS}} for q, v in values.items()]
    return {"golden": "g.jsonl", "split": "test", "modes": {"hybrid_rerank": {"per_question": per_q}}}


def test_pairs_by_question_not_by_order():
    res = compare(_run({"a": 0.0, "b": 1.0, "c": 0.5}), _run({"c": 0.5, "b": 1.0, "a": 1.0}), n_resamples=200)
    d = res["metrics"]["recall@10"]
    assert (d["better"], d["worse"]) == (1, 0)
    assert d["mean_diff"] == pytest.approx(1 / 3)
    assert d["after"] - d["before"] == pytest.approx(d["mean_diff"])
    assert d["ci_low"] <= d["mean_diff"] <= d["ci_high"]


def test_refuses_different_questions():
    with pytest.raises(ValueError, match="different questions"):
        compare(_run({"a": 1.0}), _run({"b": 1.0}))
