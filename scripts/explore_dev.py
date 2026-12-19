"""Dev-split experiments on fusion and reranking, with cached vectors and reranker scores.

    python scripts/explore_dev.py first                      # dense / BM25 / fusion variants, no reranker
    python scripts/explore_dev.py score --input prod         # score candidates with one reranker + input (cached)
    python scripts/explore_dev.py rank --input prod          # rank from cached scores: depth and score mixing
    python scripts/explore_dev.py ablate --out NAME          # each reranker change alone and combined (cached scores)

Only the dev split of the drafted set is loaded, so nothing here can be tuned on test questions.
Caches go to .cache/explore (gitignored); `score` saves after every question and resumes.
Results guide the choice of settings. Reported numbers come from run_ablation on the real pipeline.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys

import numpy as np

from scirag import runtime
from scirag.config import PROJECT_ROOT, get_settings
from scirag.eval.dataset import DRAFTED_PATH, evidence_hit_vector, load_golden
from scirag.eval.metrics import mean, mrr, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from scirag.retrieval.sparse import build_match_query

CACHE = PROJECT_ROOT / ".cache" / "explore"
PROD_BM25 = (0.5, 0.0, 1.0)  # title, section, text weights used by the app


def halves(text: str, overlap: int = 20) -> list[str]:
    """One or two overlapping windows, so no window is cut off at 512 tokens."""
    ws = text.split()
    if len(ws) <= 180:
        return [text]
    m = len(ws) // 2
    return [" ".join(ws[: m + overlap]), " ".join(ws[m - overlap:])]


def windows(text: str, size: int = 150, stride: int = 110) -> list[str]:
    ws = text.split()
    if len(ws) <= size:
        return [text]
    starts = [*range(0, len(ws) - size, stride), len(ws) - size]
    return [" ".join(ws[i:i + size]) for i in starts]


# How a chunk is shown to a model. With several windows the best score counts (MaxP).
INPUTS = {
    "text": lambda title, section, text: [text],
    "prod": lambda title, section, text: [f"{title}\n{section}\n{text}"],
    "half": lambda title, section, text: [f"{title}\n{section}\n{w}" for w in halves(text)],
    "bare_half": lambda title, section, text: halves(text),
    "w150": lambda title, section, text: [f"{title}\n{section}\n{w}" for w in windows(text)],
}


def rrf(lists, k: float = 60, weights=(1.0, 1.0)) -> list[tuple[int, float]]:
    s: dict[int, float] = {}
    for w, ranked in zip(weights, lists):
        for r, (d, _) in enumerate(ranked, 1):
            s[d] = s.get(d, 0.0) + w / (k + r)
    return sorted(s.items(), key=lambda x: -x[1])


def convex(dense, sparse, alpha: float) -> list[tuple[int, float]]:
    """Score fusion from Bruch et al. (arXiv 2210.11934): min is the lowest possible score
    (cosine -1, bm25 0), max is the query's best. ``alpha`` is the weight of the dense side."""
    def scale(hits, lo):
        hi = max((s for _, s in hits), default=lo)
        return {d: (s - lo) / (hi - lo + 1e-9) for d, s in hits}

    a, b = scale(dense, -1.0), scale(sparse, 0.0)
    ids = list(dict.fromkeys([*a, *b]))
    return sorted(((d, alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0)) for d in ids), key=lambda x: -x[1])


class Lab:
    def __init__(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        s = get_settings()
        with sqlite3.connect(s.resolve(s.paths.sqlite_path)) as db:
            self.rows = db.execute("SELECT chunk_id, paper_id, title, section, text FROM chunk "
                                   "ORDER BY paper_id, chunk_index").fetchall()
        self.items = [it for it in load_golden(DRAFTED_PATH, "dev") if it.answerable and it.evidence]
        self.fts = sqlite3.connect(":memory:")
        self.fts.execute("CREATE VIRTUAL TABLE f USING fts5(title, section, text, "
                         "tokenize='porter unicode61 remove_diacritics 2')")
        self.fts.executemany("INSERT INTO f(rowid, title, section, text) VALUES (?,?,?,?)",
                             [(i + 1, *r[2:]) for i, r in enumerate(self.rows)])
        self._vec: dict = {}

    def _cached(self, name, make):
        if name not in self._vec:
            p = CACHE / f"{name}.pkl"
            if not p.exists():
                p.write_bytes(pickle.dumps(make()))
            self._vec[name] = pickle.loads(p.read_bytes())
        return self._vec[name]

    def dense(self, q: str, variant: str = "prod", k: int = 30) -> list[tuple[int, float]]:
        def docs():
            pairs = [(i, x) for i, r in enumerate(self.rows) for x in INPUTS[variant](*r[2:])]
            return np.array(runtime.embedder().encode_documents([x for _, x in pairs]), "f4"), [i for i, _ in pairs]

        vecs, owner = self._cached(f"dense_{variant}", docs)
        best = np.full(len(self.rows), -9.0)
        np.maximum.at(best, owner, vecs @ self._query(q))
        return [(int(d), float(best[d])) for d in np.argsort(-best, kind="stable")[:k]]

    def _query(self, q: str):
        qs = self._cached("queries", dict)
        if q not in qs:
            qs[q] = np.array(runtime.embedder().encode_query(q), "f4")
            (CACHE / "queries.pkl").write_bytes(pickle.dumps(qs))
        return qs[q]

    def sparse(self, q: str, weights=PROD_BM25, k: int = 30) -> list[tuple[int, float]]:
        cols = "{title section text}" if weights[1] else "{title text}"
        rows = self.fts.execute("SELECT rowid, bm25(f, ?, ?, ?) AS s FROM f WHERE f MATCH ? ORDER BY s LIMIT ?",
                                (*weights, f"{cols} : ({build_match_query(q)})", k))
        return [(i - 1, -s) for i, s in rows]

    def report(self, label: str, rank, at=(20, 30)) -> None:
        m: dict[str, list[float]] = {}
        for it in self.items:
            ids = [d for d, _ in rank(it.question)][: max(10, *at)]
            hits = [evidence_hit_vector(self.rows[d][1], self.rows[d][4], it.evidence) for d in ids]
            n = len(it.evidence)
            for key, v in (("R5", recall_at_k(hits, n, 5)), ("R10", recall_at_k(hits, n, 10)), ("MRR", mrr(hits[:10])),
                           ("nDCG10", ndcg_at_k(hits, n, 10)), *((f"R{c}", recall_at_k(hits, n, c)) for c in at)):
                m.setdefault(key, []).append(v)
        print(f"{label:42s}" + "  ".join(f"{k} {mean(v):.3f}" for k, v in m.items()), flush=True)


def first(lab: Lab, args) -> None:
    for v in args.dense_inputs:
        lab.report(f"dense {v}", lambda q, v=v: lab.dense(q, v))
    for w in (PROD_BM25, (1, 0, 1), (2, 0, 1), (0.5, 0.5, 1), (1, 1, 1), (2, 1, 1)):
        lab.report(f"bm25 title,section,text={w}", lambda q, w=w: lab.sparse(q, w))
    for v in args.dense_inputs:
        for k, w in ((60, (1, 1)), (10, (1, 1)), (5, (1, 1)), (60, (1, 2)), (10, (1, 2)), (60, (1, 3))):
            lab.report(f"{v} rrf k={k} weights={w}", lambda q, v=v, k=k, w=w: rrf([lab.dense(q, v), lab.sparse(q)], k, w))
        for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            lab.report(f"{v} convex alpha={a}", lambda q, v=v, a=a: convex(lab.dense(q, v), lab.sparse(q), a))


def _scores_path(args):
    return CACHE / f"rerank_{args.model.split('/')[-1]}_{args.max_length}_{args.input}.pkl"


def candidates(lab: Lab, q: str, args) -> list[tuple[int, float]]:
    d, s = lab.dense(q), lab.sparse(q)
    return rrf([d, s]) if args.alpha is None else convex(d, s, args.alpha)


def score(lab: Lab, args) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    path = _scores_path(args)
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    model = CrossEncoder(args.model, max_length=args.max_length, device="cpu")
    for it in lab.items:
        q = it.question
        todo = [d for d, _ in candidates(lab, q, args)[: args.depth] if (q, d) not in cache]
        pairs = [(d, x) for d in todo for x in INPUTS[args.input](*lab.rows[d][2:])]
        if not pairs:
            continue
        raw = model.predict([(q, x) for _, x in pairs], batch_size=16, show_progress_bar=False,
                            activation_fn=torch.nn.Identity())
        for (d, _), v in zip(pairs, raw):
            cache[q, d] = max(cache.get((q, d), float("-inf")), float(v))
        path.write_bytes(pickle.dumps(cache))
    print(f"{path.name}: {len(cache)} scores")


def rank(lab: Lab, args) -> None:
    cache = pickle.loads(_scores_path(args).read_bytes())
    lab.report("candidates only", lambda q: candidates(lab, q, args))
    for depth in (10, 15, 20, 30):
        if depth > args.depth:
            continue
        # mix > 0 adds the first-stage score (scaled 0..1 per query) to the reranker logit
        for mix in (0.0, 1.0, 2.0, 4.0, 8.0):
            def ranked(q, depth=depth, mix=mix):
                c = candidates(lab, q, args)
                head, top = c[:depth], c[0][1]
                head = sorted(((d, cache[q, d] + mix * s / top) for d, s in head), key=lambda x: -x[1])
                return head + c[depth:]

            lab.report(f"depth={depth} mix={mix}", ranked)


def ablate(lab: Lab, args) -> None:
    """All eight on/off combinations of the three changes, against the default setup."""
    names = {(False, False): "text", (True, False): "prod", (False, True): "bare_half", (True, True): "half"}
    runs = []
    for (context, split), args.input in names.items():
        cache = pickle.loads(_scores_path(args).read_bytes())
        for depth in (30, 20):
            rows = []
            for it in lab.items:
                q, n = it.question, len(it.evidence)
                c = candidates(lab, q, args)
                ids = [*sorted((d for d, _ in c[:depth]), key=lambda d: -cache[q, d]), *(d for d, _ in c[depth:])]
                hits = [evidence_hit_vector(lab.rows[d][1], lab.rows[d][4], it.evidence) for d in ids[:10]]
                rows.append({"qid": it.qid, "n_evidence": n, "recall@5": recall_at_k(hits, n, 5),
                             "recall@10": recall_at_k(hits, n, 10), "mrr": mrr(hits), "ndcg@10": ndcg_at_k(hits, n, 10)})
            runs.append({"candidates": depth, "add_context": context, "split_long": split, "per_question": rows})
    base = runs[0]["per_question"]
    for r in runs:
        rows = r["per_question"]
        for m in ("recall@5", "recall@10", "mrr", "ndcg@10"):
            r[m] = mean([x[m] for x in rows])
            r[f"{m}_vs_default"] = paired_bootstrap_ci([x[m] for x in base], [x[m] for x in rows], n_resamples=10_000)
        for label, keep in (("one", lambda n: n == 1), ("several", lambda n: n > 1)):
            part = [x["recall@10"] for x in rows if keep(x["n_evidence"])]
            r[f"recall@10_{label}"], r[f"n_{label}"] = mean(part), len(part)
        print(r["candidates"], f"context={r['add_context']!s:5} split={r['split_long']!s:5}",
              *(f"{m} {r[m]:.3f}" for m in ("recall@5", "recall@10", "mrr", "ndcg@10")),
              f"| R10 one ({r['n_one']}) {r['recall@10_one']:.3f} several ({r['n_several']}) {r['recall@10_several']:.3f}")
    if args.out:
        path = PROJECT_ROOT / "eval" / "results" / f"{args.out}.json"
        path.write_text(json.dumps({"golden": DRAFTED_PATH.name, "split": "dev", "model": args.model, "runs": runs}, indent=2),
                        encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("first", "score", "rank", "ablate"))
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--input", choices=sorted(INPUTS), default="text")
    ap.add_argument("--dense-inputs", nargs="*", choices=sorted(INPUTS), default=["prod"])
    ap.add_argument("--alpha", type=float, default=None, help="convex fusion weight; default is RRF k=60")
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--out", default=None, help="result file name for `ablate`")
    args = ap.parse_args(argv)
    {"first": first, "score": score, "rank": rank, "ablate": ablate}[args.step](Lab(), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
