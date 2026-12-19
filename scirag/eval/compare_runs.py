"""Paired comparison of two ablation result files, question by question.

    python -m scirag.eval.compare_runs --before eval/results/A.json --after eval/results/B.json --out NAME

Both files must cover the same questions. Writes eval/results/<NAME>.json with the means and a
paired bootstrap 95% CI (10,000 resamples over questions) for each metric. Latency is left out:
runs made on different occasions cannot be compared on time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import mean, paired_bootstrap_ci
from .report import RESULTS_DIR

METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10")


def compare(before: dict, after: dict, mode_before: str = "hybrid_rerank", mode_after: str = "hybrid_rerank",
            n_resamples: int = 10_000) -> dict:
    a = {q["qid"]: q for q in before["modes"][mode_before]["per_question"]}
    b = {q["qid"]: q for q in after["modes"][mode_after]["per_question"]}
    if a.keys() != b.keys():
        raise ValueError("the two runs cover different questions")
    out = {"golden": after["golden"], "split": after.get("split"), "n_questions": len(a),
           "mode_before": mode_before, "mode_after": mode_after, "metrics": {}}
    for m in METRICS:
        x, y = [a[q][m] for q in a], [b[q][m] for q in a]
        out["metrics"][m] = {
            "before": mean(x), "after": mean(y), **paired_bootstrap_ci(x, y, n_resamples=n_resamples),
            "better": sum(v > u for u, v in zip(x, y)), "worse": sum(v < u for u, v in zip(x, y)),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--mode-before", default="hybrid_rerank")
    ap.add_argument("--mode-after", default="hybrid_rerank")
    ap.add_argument("--out", required=True, help="result name without extension")
    args = ap.parse_args(argv)
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.before, args.after)]
    res = compare(*runs, args.mode_before, args.mode_after)
    res["before_file"], res["after_file"] = Path(args.before).name, Path(args.after).name
    res["before_config"], res["after_config"] = runs[0]["config"], runs[1]["config"]
    path = RESULTS_DIR / f"{args.out}.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for m, d in res["metrics"].items():
        print(f"{m:10s} {d['before']:.3f} -> {d['after']:.3f}  {d['mean_diff']:+.3f} "
              f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  better {d['better']}, worse {d['worse']}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
