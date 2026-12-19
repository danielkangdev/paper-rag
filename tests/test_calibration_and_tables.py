"""Calibrate on one split, evaluate frozen thresholds on another, and render both README tables."""

import importlib.util
import json

from scirag.config import PROJECT_ROOT
from scirag.eval import report
from scirag.eval.dataset import Evidence, GoldenItem, save_golden
from scirag.retrieval.modes import SearchResult

from .test_reranker_inputs import _hit

spec = importlib.util.spec_from_file_location("calibrate_abstain", PROJECT_ROOT / "scripts" / "calibrate_abstain.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def _golden(path):
    items = []
    for split in ("dev", "test"):
        for i in range(4):
            for ans in (True, False):
                items.append(GoldenItem(
                    qid=f"{split}{i}{'a' if ans else 'n'}", question=f"{'good' if ans else 'bad'} {split}",
                    answerable=ans, split=split, gold_answer="x",
                    evidence=[Evidence(paper_id="p", quote="q")] if ans else []))
    save_golden(items, path)


def _search(question, mode, top_k):
    h = _hit("c", "text")
    h.score_rerank = h.score_dense = 0.9 if question.startswith("good") else 0.1
    return SearchResult(question, mode, [h])


def test_evaluate_uses_frozen_thresholds_and_only_its_split(tmp_path, monkeypatch):
    golden, frozen, out = tmp_path / "g.jsonl", tmp_path / "cal.json", tmp_path / "eval.json"
    _golden(golden)
    monkeypatch.setattr(cal, "search", _search)
    cal.main(["--golden", str(golden), "--split", "dev", "--out", str(frozen)])
    d = json.loads(frozen.read_text(encoding="utf-8"))
    assert d["split"] == "dev" and 0.1 < d["rerank"]["threshold_low"] <= 0.9

    d["rerank"]["threshold_low"] = 0.05  # would refuse nothing; evaluation must not re-pick
    frozen.write_text(json.dumps(d), encoding="utf-8")
    cal.main(["--golden", str(golden), "--split", "test", "--evaluate", str(frozen), "--out", str(out)])
    e = json.loads(out.read_text(encoding="utf-8"))
    assert (e["threshold_low"], e["abstain_success"], e["false_refusal"]) == (0.05, 0.0, 0.0)
    assert {q["qid"][:4] for q in e["per_question"]} == {"test"}


def test_readme_matches_the_result_files():
    text = report.README.read_text(encoding="utf-8")
    for table in (report.split_rerank_table(), report.ablate_table(), report.abstain_update_table()):
        assert table and table in text
