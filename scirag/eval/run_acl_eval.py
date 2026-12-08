"""Access-control evaluation on the simulated enterprise corpus.

    scirag import data/enterprise --manifest data/enterprise/manifest.yaml   # once
    python -m scirag.eval.run_acl_eval

For every user in the manifest, every query in ``eval/enterprise_queries.jsonl`` and
every retrieval mode, it checks each returned chunk against an *independent oracle*:
the ACL recomputed from the manifest file, not read back from the database. It reports

* unauthorized hits in the top 10 (the leak count; should be 0),
* the same count with filtering switched off, i.e. what the queries would have exposed,
* chunks the reranker saw and chunks placed in the LLM prompt that the user may not read,
* recall of the target document for users who *are* allowed to read it, with and
  without filtering (filtering should not cost authorized users anything),
* revocation and group-removal checks on the real index with real models,
* the latency cost of filtering on the arXiv golden questions.

Writes eval/results/acl_eval_<date>.json and .md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import yaml

from .. import runtime
from ..auth import identity_for_user
from ..config import PROJECT_ROOT
from ..rag import qa
from ..retrieval.hybrid import hybrid_candidates
from ..retrieval.modes import MODES, search
from .dataset import GOLDEN_PATH, load_golden
from .metrics import mean, percentile

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
MANIFEST = PROJECT_ROOT / "data" / "enterprise" / "manifest.yaml"
QUERIES = PROJECT_ROOT / "eval" / "enterprise_queries.jsonl"


class Oracle:
    """Who may read what, computed from the manifest alone."""

    def __init__(self, manifest: dict):
        self.m = manifest

    def doc_acl(self, rel: str) -> set[str]:
        spec = (self.m.get("documents") or {}).get(rel)
        if spec and spec.get("acl"):
            return set(spec["acl"])
        return set(self.m["banks"][rel.split("/", 1)[0]]["acl"])

    def user_principals(self, user: str) -> set[str]:
        return {"public", f"user:{user}", *(f"group:{g}" for g in self.m["users"][user]["groups"])}

    def allowed(self, user: str, paper_id: str) -> bool:
        if not paper_id.startswith("doc:"):
            return True  # arXiv papers are public
        return bool(self.doc_acl(paper_id[4:]) & self.user_principals(user))


def _pid(rel: str) -> str:
    return f"doc:{rel}"


def _chat_stub(messages):  # the LLM is not needed to see what would be sent to it
    return "Stub answer [E1]."


def leakage(oracle: Oracle, users: list[str], queries: list[dict], k: int) -> dict:
    per_mode = {}
    for mode in MODES:
        row = {"queries": 0, "hits": 0, "unauthorized_hits": 0, "queries_with_leak": 0,
               "unfiltered_hits": 0, "unfiltered_unauthorized_hits": 0,
               "target_allowed_pairs": 0, "target_recall_filtered": [], "target_recall_unfiltered": [],
               "target_denied_pairs": 0, "denied_target_in_filtered": 0, "denied_target_in_unfiltered": 0,
               "rerank_candidates": 0, "rerank_candidates_unauthorized": 0,
               "llm_evidence": 0, "llm_evidence_unauthorized": 0}
        unfiltered = {q["qid"]: [h.paper_id for h in search(q["query"], mode=mode, top_k=k, principals=None).hits]
                      for q in queries}
        for u in users:
            principals = identity_for_user(u).principals
            for q in queries:
                if mode == "hybrid_rerank":
                    ans = qa.answer(q["query"], top_k=k, principals=principals, chat_fn=_chat_stub)
                    chunks = runtime.sqlite_store().get_chunks(ans["retrieved"], None)
                    docs = [chunks[c]["paper_id"] for c in ans["retrieved"]]
                    ev = [e["paper_id"] for e in ans["evidence"]]
                    row["llm_evidence"] += len(ev)
                    row["llm_evidence_unauthorized"] += sum(not oracle.allowed(u, d) for d in ev)
                    cands, _ = hybrid_candidates(q["query"], top_k_dense=30, top_k_sparse=30, rrf_k=60,
                                                 principals=principals)
                    row["rerank_candidates"] += len(cands)
                    row["rerank_candidates_unauthorized"] += sum(not oracle.allowed(u, h.paper_id) for h in cands)
                else:
                    docs = [h.paper_id for h in search(q["query"], mode=mode, top_k=k, principals=principals).hits]
                bad = sum(not oracle.allowed(u, d) for d in docs)
                row["queries"] += 1
                row["hits"] += len(docs)
                row["unauthorized_hits"] += bad
                row["queries_with_leak"] += bad > 0
                unf = unfiltered[q["qid"]]
                row["unfiltered_hits"] += len(unf)
                row["unfiltered_unauthorized_hits"] += sum(not oracle.allowed(u, d) for d in unf)
                target = _pid(q["target"])
                if oracle.allowed(u, target):
                    row["target_allowed_pairs"] += 1
                    row["target_recall_filtered"].append(float(target in docs))
                    row["target_recall_unfiltered"].append(float(target in unf))
                else:
                    row["target_denied_pairs"] += 1
                    row["denied_target_in_filtered"] += target in docs
                    row["denied_target_in_unfiltered"] += target in unf
        row["target_recall_filtered"] = round(mean(row["target_recall_filtered"]), 4)
        row["target_recall_unfiltered"] = round(mean(row["target_recall_unfiltered"]), 4)
        row["unauthorized_rate"] = round(row["unauthorized_hits"] / max(1, row["hits"]), 4)
        row["unfiltered_unauthorized_rate"] = round(
            row["unfiltered_unauthorized_hits"] / max(1, row["unfiltered_hits"]), 4)
        per_mode[mode] = row
        logging.warning("leakage %s: %s unauthorized of %s hits", mode, row["unauthorized_hits"], row["hits"])
    return per_mode


def revocation_checks() -> list[dict]:
    """Change permissions on the live index and confirm the next query reflects it."""
    from ..ingest import pipeline

    store = runtime.sqlite_store()
    out = []
    comp, q = _pid("hr/compensation-bands-2026.md"), "What is the salary band for L5 engineers?"

    def sees(user: str) -> bool:
        p = identity_for_user(user).principals
        return any(comp in {h.paper_id for h in search(q, mode=m, top_k=10, principals=p).hits} for m in MODES)

    before = sees("carol")
    pipeline.change_acl(comp, revoke=["group:finance"])
    after = sees("carol")
    pipeline.change_acl(comp, grant=["group:finance"])
    out.append({"check": "document ACL revoke (finance loses compensation bands)",
                "before": before, "after_revoke": after, "after_regrant": sees("carol"),
                "passed": before and not after})
    before = sees("bob")
    store.remove_member("hr", "bob")
    after = sees("bob")
    store.add_member("hr", "bob")
    out.append({"check": "group membership removal (bob leaves hr)", "before": before,
                "after_revoke": after, "after_regrant": sees("bob"), "passed": before and not after})
    return out


def filter_latency(k: int, repeats: int = 3) -> dict:
    """p50/p95 per mode on the arXiv golden questions: unrestricted vs. a filtered caller."""
    items = [it for it in load_golden(GOLDEN_PATH) if it.answerable and it.evidence]
    callers = {"unfiltered": None, "public": frozenset({"public"}),
               "frank (5 groups)": identity_for_user("frank").principals}
    out = {}
    for mode in ("dense", "sparse", "hybrid"):
        lat = {c: [] for c in callers}
        for p in callers.values():  # warm-up
            search(items[0].question, mode=mode, top_k=k, principals=p)
        for _ in range(repeats):
            for it in items:
                for c, p in callers.items():  # interleaved so drift hits every caller equally
                    t0 = time.perf_counter()
                    search(it.question, mode=mode, top_k=k, principals=p)
                    lat[c].append((time.perf_counter() - t0) * 1000)
        out[mode] = {c: {"p50": round(percentile(v, 50), 1), "p95": round(percentile(v, 95), 1)}
                     for c, v in lat.items()}
    return out


def render(res: dict, file: str = "acl_eval_*.json") -> str:
    L = [f"{res['n_users']} users x {res['n_queries']} queries x 4 modes, top-{res['k']}. Corpus: "
         f"{res['corpus']['documents']} documents ({res['corpus']['enterprise_documents']} enterprise). "
         "Oracle = ACLs recomputed from the manifest file.", "",
         "| Mode | Hits checked | Unauthorized (filtered) | Unauthorized without filter | "
         "Target recall@10, allowed users (filtered / unfiltered) | Denied target shown (filtered / unfiltered) |",
         "|---|---:|---:|---:|---:|---:|"]
    for m, r in res["leakage"].items():
        L.append(f"| {m} | {r['hits']} | {r['unauthorized_hits']} ({r['unauthorized_rate']:.1%}) | "
                 f"{r['unfiltered_unauthorized_hits']} ({r['unfiltered_unauthorized_rate']:.1%}) | "
                 f"{r['target_recall_filtered']:.3f} / {r['target_recall_unfiltered']:.3f} | "
                 f"{r['denied_target_in_filtered']} / {r['denied_target_in_unfiltered']} of {r['target_denied_pairs']} |")
    hr = res["leakage"]["hybrid_rerank"]
    L += ["", f"Reranker inputs checked: {hr['rerank_candidates']}, unauthorized: {hr['rerank_candidates_unauthorized']}. "
          f"LLM evidence passages checked: {hr['llm_evidence']}, unauthorized: {hr['llm_evidence_unauthorized']}.", "",
          "| Permission change on the live index | Before | After | Restored | Passed |", "|---|---|---|---|---|"]
    for c in res["revocation"]:
        L.append(f"| {c['check']} | {c['before']} | {c['after_revoke']} | {c['after_regrant']} | {c['passed']} |")
    if res["latency"]:
        cols = list(next(iter(res["latency"].values())))
        L += ["", "Filtering latency on the 44 arXiv golden questions (ms, p50 / p95, 3 interleaved repeats):", "",
              "| Mode | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        for m, row in res["latency"].items():
            L.append(f"| {m} | " + " | ".join(f"{v['p50']} / {v['p95']}" for v in row.values()) + " |")
    L += ["", f"Source: `eval/results/{file}`."]
    return "\n".join(L)


def write_markdown(res: dict, path: Path) -> Path:
    body = render(res, path.with_suffix(".json").name)
    path.write_text(f"# Access-control evaluation ({res['created_at'][:10]})\n\n{body}\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    oracle = Oracle(manifest)
    queries = [json.loads(x) for x in QUERIES.read_text(encoding="utf-8").splitlines() if x.strip()]
    docs = runtime.sqlite_store().all_docs()
    enterprise = [d for d in docs if d["paper_id"].startswith("doc:")]
    missing = {_pid(q["target"]) for q in queries} - {d["paper_id"] for d in enterprise}
    if missing:
        raise SystemExit(f"enterprise corpus not imported ({len(missing)} targets missing); run "
                         "`scirag import data/enterprise --manifest data/enterprise/manifest.yaml`")
    users = sorted(manifest["users"])
    res = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "k": args.k, "n_users": len(users), "n_queries": len(queries),
        "corpus": {"documents": len(docs), "enterprise_documents": len(enterprise)},
        "leakage": leakage(oracle, users, queries, args.k),
        "revocation": revocation_checks(),
        "latency": {} if args.skip_latency else filter_latency(args.k),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"acl_eval_{dt.date.today().isoformat()}"
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = write_markdown(res, RESULTS_DIR / f"{stem}.md")
    print(md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
