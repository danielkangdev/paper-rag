"""Calibrate on one split, evaluate frozen thresholds on another, and render both tables."""

import importlib.util
import json

import pytest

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


def test_evaluate_uses_frozen_thresholds_and_only_its_split(tmp_path, monkeypatch, settings):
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


def _frozen(path, aggregate, **extra):
    path.write_text(json.dumps({"aggregate": aggregate, "rerank": {"threshold_low": 0.5}, **extra}), encoding="utf-8")


def test_evaluate_uses_the_aggregate_of_the_calibration(tmp_path, monkeypatch, settings):
    def three_hits(question, mode, top_k):
        hits = [_hit(c, "text") for c in "abc"]
        for h, s in zip(hits, (0.9, 0.1, 0.1)):  # top-1 is above 0.5, the mean of three is below
            h.score_rerank = h.score_dense = s
        return SearchResult(question, mode, hits)

    golden, frozen, out = tmp_path / "g.jsonl", tmp_path / "cal.json", tmp_path / "eval.json"
    _golden(golden)
    monkeypatch.setattr(cal, "search", three_hits)
    refused = {}
    for agg in ("max", "mean_top3"):
        _frozen(frozen, agg)
        cal.main(["--golden", str(golden), "--split", "test", "--evaluate", str(frozen), "--out", str(out)])
        refused[agg] = json.loads(out.read_text(encoding="utf-8"))["abstain_success"]
    assert refused == {"max": 0.0, "mean_top3": 1.0}


def test_evaluate_checks_the_reranker_settings(tmp_path, monkeypatch, settings, capsys):
    golden, frozen, out = tmp_path / "g.jsonl", tmp_path / "cal.json", tmp_path / "eval.json"
    _golden(golden)
    monkeypatch.setattr(cal, "search", _search)
    args = ["--golden", str(golden), "--split", "test", "--evaluate", str(frozen), "--out", str(out)]
    _frozen(frozen, "max")
    cal.main(args)
    assert "warning" in capsys.readouterr().err
    _frozen(frozen, "max", reranker_settings=cal.reranker_settings())
    cal.main(args)
    assert "warning" not in capsys.readouterr().err
    assert json.loads(out.read_text(encoding="utf-8"))["reranker_settings"] == cal.reranker_settings()
    settings.reranker.split_long = not settings.reranker.split_long
    with pytest.raises(SystemExit, match="split_long"):
        cal.main(args)


def test_experiments_doc_matches_the_result_files():
    text = report.EXPERIMENTS.read_text(encoding="utf-8")
    for table in (report.split_rerank_table(), report.ablate_table(), report.abstain_update_table()):
        assert table and table in text


def test_committed_figures_match_the_result_files():
    from scirag.eval import figures

    for name, draw in figures.FIGURES.items():
        for theme in figures.THEMES:
            assert (figures.OUT / f"{name}-{theme}.svg").read_text(encoding="utf-8") == draw(theme)


def test_docs_links_point_to_real_files_and_headings():
    import re

    from scirag.config import PROJECT_ROOT

    def anchors(path):
        heads = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
        return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in heads}

    for md in [PROJECT_ROOT / "README.md", *(PROJECT_ROOT / "docs").glob("*.md")]:
        links = re.findall(r"\]\(([^)\s]+)\)|(?:href|src|srcset)=\"([^\"]+)\"", md.read_text(encoding="utf-8"))
        for link in (a or b for a, b in links):
            if link.startswith("http"):
                continue
            target, _, frag = link.partition("#")
            path = (md.parent / target).resolve() if target else md
            assert path.exists(), f"{md.name}: {link}"
            assert not frag or frag in anchors(path), f"{md.name}: {link}"
