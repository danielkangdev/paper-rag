"""Markdown rendering of eval results, and table injection into docs/EXPERIMENTS.md.

    python -m scirag.eval.report --docs   # refresh its tables from the latest JSON

Every number in those tables comes from eval/results/*.json via this module.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
EXPERIMENTS = PROJECT_ROOT / "docs" / "EXPERIMENTS.md"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def ablation_table(res: dict) -> str:
    lines = [
        "| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency | p95 latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, m in res["modes"].items():
        lines.append(
            f"| `{mode}` | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} | "
            f"{m['ndcg@10']:.3f} | {m['latency_p50_ms']:.0f} ms | {m['latency_p95_ms']:.0f} ms |"
        )
    b = res.get("bootstrap_recall@10_hybrid_rerank_vs_dense")
    if b:
        lines.append("")
        lines.append(
            f"Recall@10, `hybrid_rerank` − `dense`: **{b['mean_diff']:+.3f}** "
            f"(paired bootstrap 95% CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}], "
            f"{b['n_resamples']} resamples over {b['n_questions']} questions)."
        )
    c = res["corpus"]
    cfg = res["config"]
    lines.append("")
    lines.append(
        f"{res['n_questions']} answerable questions / {res['n_evidence']} evidence quotes; "
        f"corpus {c['papers']} papers / {c['chunks']} chunks; embedding `{cfg['embedding']}`, "
        f"reranker `{cfg['reranker']}`, CPU. Source: `eval/results/{res.get('_file', 'ablation_*.json')}`."
    )
    return "\n".join(lines)


def write_ablation_markdown(res: dict, path: Path) -> Path:
    path.write_text(f"# Retrieval ablation ({res['created_at']})\n\n{ablation_table(res)}\n", encoding="utf-8")
    return path


def answer_table(res: dict) -> str:
    a, b = res["configs"]["A"], res["configs"]["B"]
    rows = [
        ("Citation existence rate (cited ids exist in the evidence given)", "citation_existence", True),
        ("Citation precision (cited chunk contains a gold quote)", "citation_precision", True),
        ("Abstention success (unanswerable questions refused)", "abstain_success", True),
        ("False refusal (answerable questions refused)", "false_refusal", False),
        ("Ungrounded answer rate (LLM judge: ≥1 unsupported sentence)", "ungrounded_rate", False),
    ]
    lines = ["| Metric | A: baseline (no abstention, no citation check) | B: full system |",
             "| --- | ---: | ---: |"]
    for label, key, _ in rows:
        lines.append(f"| {label} | {_pct(a.get(key))} | {_pct(b.get(key))} |")
    n_neg = res["n_unanswerable"]
    lines.append(f"| LLM calls made for the {n_neg} unanswerable questions | "
                 f"{n_neg - a['system_abstentions']} | {n_neg - b['system_abstentions']} |")
    lines.append("")
    lines.append(
        f"Sentences the judge left unlabelled (excluded, never counted as unsupported): "
        f"A {a.get('unjudged_sentences', 0)}, B {b.get('unjudged_sentences', 0)}. "
        f"{res['n_answerable']} answerable + {res['n_unanswerable']} unanswerable questions; "
        f"generator `{res['chat_model']}`, judge `{res['judge_model']}`. "
        f"Source: `eval/results/{res.get('_file', 'answer_eval_*.json')}`."
    )
    return "\n".join(lines)


def latest(prefix: str) -> tuple[dict, str] | None:
    files = sorted(p for p in RESULTS_DIR.glob(f"{prefix}_*.json") if re.search(r"\d{4}-\d{2}-\d{2}(\.json)$", p.name))
    if not files:
        return None
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    data["_file"] = files[-1].name
    return data, files[-1].name


def _inject(text: str, marker: str, body: str) -> str:
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    return pattern.sub(lambda _m: f"{start}\n{body}\n{end}", text)


def update_docs() -> None:
    text = EXPERIMENTS.read_text(encoding="utf-8")
    abl = latest("ablation")
    if abl:
        text = _inject(text, "ablation", ablation_table(abl[0]))
    ans = latest("answer_eval")
    if ans:
        text = _inject(text, "answer-eval", answer_table(ans[0]))
    v1 = sorted(RESULTS_DIR.glob("answer_eval_*_v1_weakhint.json"))
    if v1:
        d = json.loads(v1[-1].read_text(encoding="utf-8"))
        b = d["configs"]["B"]
        text = _inject(text, "answer-v1", (
            f"First run (`eval/results/{v1[-1].name}`): with a prompt hint on weak evidence, B wrongly "
            f"refused {_pct(b['false_refusal'])} of answerable questions; the `{d['judge_model']}` judge "
            f"rated almost every sentence supported. Both were fixed before the run above (hint removed; "
            f"judge switched, refusal sentences post-checked); see `eval/judge_prompt.md`."))
    caps = sorted(RESULTS_DIR.glob("ablation_*_cap2.json"))
    if abl and caps:
        text = _inject(text, "cap", cap_comparison(json.loads(caps[-1].read_text(encoding="utf-8")),
                                                   abl[0], caps[-1].name))
    reg = regression_table()
    if reg:
        text = _inject(text, "regression", reg)
    acl = latest("acl_eval")
    if acl:
        from .run_acl_eval import render as render_acl

        text = _inject(text, "acl", render_acl(acl[0], acl[1]))
    srv = latest("server_filter")
    if srv:
        d = srv[0]
        cells = " | ".join(f"{k}: {v['p50']} / {v['p95']} ms" for k, v in d["dense_search_ms"].items())
        text = _inject(text, "server-filter", (
            f"Dense search p50 / p95, {d['queries']} queries x {d['repeats']}, HTTP included: {cells}. "
            f"Filtered results identical to the embedded mode: {d['filtered_results_equal_embedded_mode']}. "
            f"Source: `eval/results/{srv[1]}`."))
    life = latest("lifecycle_eval")
    if life:
        from .run_lifecycle_eval import render as render_life

        text = _inject(text, "lifecycle", render_life(life[0], life[1]))
    cal_path = RESULTS_DIR / "abstain_calibration.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        text = _inject(text, "abstain", calibration_summary(cal))
    upd = split_rerank_table()
    if upd:
        text = _inject(text, "split-rerank", upd)
    abl_dev = ablate_table()
    if abl_dev:
        text = _inject(text, "ablate", abl_dev)
    neg = abstain_update_table()
    if neg:
        text = _inject(text, "abstain-update", neg)
    EXPERIMENTS.write_text(text, encoding="utf-8", newline="\n")


def _load(name: str) -> dict | None:
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


SPLIT_RUNS = (("drafted, test split", "compare_2026-12-19_split_test.json"),
              ("original", "compare_2026-12-19_split_orig.json"))


def split_rerank_table() -> str | None:
    """Default against split scoring: one row per question set and metric, with paired intervals."""
    found = [(label, name, d) for label, name in SPLIT_RUNS if (d := _load(name))]
    if not found:
        return None
    lines = ["| Question set | Metric | Default | Alternative | Difference [95% CI] | Better / worse |",
             "| --- | --- | ---: | ---: | --- | ---: |"]
    for label, _, d in found:
        for i, (key, title) in enumerate((("recall@5", "Recall@5"), ("recall@10", "Recall@10"),
                                          ("mrr", "MRR"), ("ndcg@10", "nDCG@10"))):
            m = d["metrics"][key]
            first = f"{label} ({d['n_questions']})" if i == 0 else ""
            lines.append(f"| {first} | {title} | {m['before']:.3f} | {m['after']:.3f} | {m['mean_diff']:+.3f} "
                         f"[{m['ci_low']:+.3f}, {m['ci_high']:+.3f}] | {m['better']} / {m['worse']} |")
    srcs = ", ".join(f"`eval/results/{name}`" for _, name, _ in found)
    return "\n".join([*lines, "", f"Mode `hybrid_rerank`; paired bootstrap over questions. Sources: {srcs}."])


def ablate_table() -> str | None:
    """Each reranker change alone and combined, on dev, with recall split by evidence count."""
    d = _load("ablate_rerank_2026-12-19_dev.json")
    if d is None:
        return None
    one, several = d["runs"][0]["n_one"], d["runs"][0]["n_several"]
    lines = [f"| Candidates | Title + section | Halves | nDCG@10 | Recall@10 | one passage ({one}) | several ({several}) |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in d["runs"]:
        lines.append(f"| {r['candidates']} | {'yes' if r['add_context'] else 'no'} | {'yes' if r['split_long'] else 'no'} "
                     f"| {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | {r['recall@10_one']:.3f} | {r['recall@10_several']:.3f} |")
    return "\n".join([*lines, "", "Dev split. Computed by `scripts/explore_dev.py` from cached reranker scores, not by the search "
                      "pipeline. Only the first and last rows were also run through the pipeline, with the same result for "
                      "every question (`ablation_2026-12-19_before_dev.json`, `ablation_2026-12-19_split_dev.json`). The "
                      "last two columns are Recall@10 by number of passages needed. Source: "
                      "`eval/results/ablate_rerank_2026-12-19_dev.json`."])


def abstain_update_table() -> str | None:
    names = (("drafted test, default", "abstain_eval_2026-12-19_before_test.json"),
             ("drafted test, alternative", "abstain_eval_2026-12-19_test.json"),
             ("original, alternative", "abstain_eval_2026-12-19_orig.json"))
    found = [(label, name, d) for label, name in names if (d := _load(name))]
    if not found:
        return None
    lines = ["| Questions | Signal (reranker score) | Threshold | Unanswerable refused | Answerable wrongly refused |",
             "| --- | --- | ---: | ---: | ---: |"]
    for label, _, d in found:
        n, p = d["n_unanswerable"], d["n_answerable"]
        lines.append(f"| {label} | {AGG_LABELS[d['aggregate']]} | {d['threshold_low']:.3f} | {round(d['abstain_success'] * n)} of {n} "
                     f"({_pct(d['abstain_success'])}) | {round(d['false_refusal'] * p)} of {p} ({_pct(d['false_refusal'])}) |")
    srcs = ", ".join(f"`eval/results/{name}`" for _, name, _ in found)
    return "\n".join([*lines, "", f"Sources: {srcs}."])


def regression_table() -> str | None:
    """The original ablation vs. the same benchmark after the knowledge-infrastructure upgrade."""
    base = latest("ablation")
    found = []
    for label, tag in (("after upgrade, anonymous caller", "post_upgrade"),
                       ("+ 17 enterprise docs, 5-group user", "acl_full_access_user")):
        files = sorted(RESULTS_DIR.glob(f"ablation_*_{tag}.json"))
        if files:
            found.append((label, json.loads(files[-1].read_text(encoding="utf-8")), files[-1].name))
    if not base or not found:
        return None
    b = base[0]
    lines = ["| Mode | Run | Recall@10 | MRR | nDCG@10 | Same top-10 as original | p50 ms |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode, bm in b["modes"].items():
        lines.append(f"| `{mode}` | original ({b['corpus']['chunks']} chunks) | {bm['recall@10']:.3f} | "
                     f"{bm['mrr']:.3f} | {bm['ndcg@10']:.3f} | | {bm['latency_p50_ms']:.0f} |")
        for label, r, _ in found:
            rm = r["modes"][mode]
            same = sum(x["top_chunks"] == y["top_chunks"] for x, y in zip(bm["per_question"], rm["per_question"]))
            lines.append(f"| | {label} ({r['corpus']['chunks']} chunks) | {rm['recall@10']:.3f} | {rm['mrr']:.3f} | "
                         f"{rm['ndcg@10']:.3f} | {same}/{len(bm['per_question'])} | {rm['latency_p50_ms']:.0f} |")
    srcs = ", ".join(f"`eval/results/{f}`" for _, _, f in found)
    lines += ["", f"Sources: `eval/results/{b['_file']}`, {srcs}."]
    return "\n".join(lines)


def cap_comparison(capped: dict, uncapped: dict, capped_file: str) -> str:
    lines = ["| Mode | Recall@10, cap 2 per paper | Recall@10, no cap | nDCG@10, cap 2 | nDCG@10, no cap |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode in ("hybrid", "hybrid_rerank"):
        c, u = capped["modes"][mode], uncapped["modes"][mode]
        lines.append(f"| `{mode}` | {c['recall@10']:.3f} | {u['recall@10']:.3f} | "
                     f"{c['ndcg@10']:.3f} | {u['ndcg@10']:.3f} |")
    lines.append("")
    lines.append(f"Source: `eval/results/{capped_file}` vs `eval/results/{uncapped['_file']}`.")
    return "\n".join(lines)


AGG_LABELS = {"max": "top-1", "mean_top3": "mean of top-3"}


def calibration_summary(cal: dict) -> str:
    r = cal["rerank"]
    loo = r.get("loocv", {})
    agg = AGG_LABELS[cal.get("aggregate", "max")]
    return (
        f"Signal: {agg} reranker score (chosen over the alternative by leave-one-out). "
        f"`threshold_low` = **{r['threshold_low']:.3f}** "
        f"(in-sample: refuses {_pct(r['abstain_success'])} of unanswerable, wrongly refuses "
        f"{_pct(r['false_refusal'])} of answerable; leave-one-out: {_pct(loo.get('abstain_success'))} / "
        f"{_pct(loo.get('false_refusal'))}). Source: `eval/results/abstain_calibration.json`."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", action="store_true")
    args = ap.parse_args(argv)
    if args.docs:
        update_docs()
        print(f"updated {EXPERIMENTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
