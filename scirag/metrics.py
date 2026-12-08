"""Service metrics: in-process counters exposed in Prometheus text format, plus usage
statistics computed from ``query_log`` / ``feedback`` / ``index_log``.

Counters live in memory (reset on restart) and answer "is the service healthy right
now"; the SQLite logs answer "how is the product used" (adoption, abstention,
feedback) and survive restarts.
"""

from __future__ import annotations

import threading
from collections import defaultdict

from . import runtime

_LOCK = threading.Lock()
_COUNTERS: dict[tuple[str, tuple], float] = defaultdict(float)
_BUCKETS = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)
_HIST: dict[tuple, list[float]] = {}  # labels -> [bucket counts..., +Inf, sum]

_HELP = {
    "scirag_requests_total": "Requests by interface, operation and outcome.",
    "scirag_access_denied_total": "Requests refused or filtered by authentication/authorization.",
    "scirag_degraded_total": "Responses served in a degraded mode, by flag.",
    "scirag_index_ops_total": "Knowledge lifecycle operations by op and outcome.",
    "scirag_log_errors_total": "Failures writing the query/feedback log (the request still succeeded).",
}


def inc(name: str, value: float = 1.0, **labels: str) -> None:
    with _LOCK:
        _COUNTERS[(name, tuple(sorted(labels.items())))] += value


def observe_latency(op: str, interface: str, ms: float) -> None:
    key = (("interface", interface), ("op", op))
    with _LOCK:
        h = _HIST.setdefault(key, [0.0] * (len(_BUCKETS) + 2))
        for i, b in enumerate(_BUCKETS):
            if ms <= b:
                h[i] += 1
        h[len(_BUCKETS)] += 1
        h[len(_BUCKETS) + 1] += ms


def reset() -> None:
    with _LOCK:
        _COUNTERS.clear()
        _HIST.clear()


def _fmt(labels: tuple) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}" if labels else ""


def prometheus_text() -> str:
    lines: list[str] = []
    with _LOCK:
        counters = dict(_COUNTERS)
        hist = {k: list(v) for k, v in _HIST.items()}
    for name in sorted({n for n, _ in counters} | set(_HELP)):
        lines += [f"# HELP {name} {_HELP.get(name, name)}", f"# TYPE {name} counter"]
        for (n, labels), v in sorted(counters.items()):
            if n == name:
                lines.append(f"{name}{_fmt(labels)} {v:g}")
    lines += ["# HELP scirag_request_latency_ms Request latency.", "# TYPE scirag_request_latency_ms histogram"]
    for labels, h in sorted(hist.items()):
        for i, b in enumerate(_BUCKETS):
            lines.append(f"scirag_request_latency_ms_bucket{_fmt(labels + (('le', str(b)),))} {h[i]:g}")
        lines.append(f"scirag_request_latency_ms_bucket{_fmt(labels + (('le', '+Inf'),))} {h[len(_BUCKETS)]:g}")
        lines.append(f"scirag_request_latency_ms_count{_fmt(labels)} {h[len(_BUCKETS)]:g}")
        lines.append(f"scirag_request_latency_ms_sum{_fmt(labels)} {h[len(_BUCKETS) + 1]:.1f}")
    try:
        c = runtime.sqlite_store().counts()
        lines += ["# HELP scirag_documents Documents in the registry by lifecycle status.",
                  "# TYPE scirag_documents gauge"]
        for k, v in sorted(c.items()):
            if k.startswith("docs_"):
                lines.append(f'scirag_documents{{status="{k[5:]}"}} {v}')
        lines += ["# HELP scirag_chunks Chunk rows (all versions).", "# TYPE scirag_chunks gauge",
                  f"scirag_chunks {c['chunk']}"]
    except Exception:
        lines.append("# registry gauges unavailable")
    return "\n".join(lines) + "\n"


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(q / 100 * (len(xs) - 1))))
    return round(xs[i], 1)


def usage_stats() -> dict:
    """Adoption and quality signals from the persistent logs."""
    store = runtime.sqlite_store()
    rows = store.query_rows()
    fb = store.feedback_rows()
    idx = store.index_rows()
    by_iface: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by_iface[r["interface"]][r["kind"]] += 1
    asks = [r for r in rows if r["kind"] == "ask"]
    lat = defaultdict(list)
    for r in rows:
        if r["latency_ms"] is not None:
            lat[r["kind"]].append(r["latency_ms"])
    reasons: dict[str, int] = defaultdict(int)
    for f in fb:
        if f["rating"] < 0:
            reasons[f["reason"] or "unspecified"] += 1
    index_ops: dict[str, int] = defaultdict(int)
    for e in idx:
        index_ops[f"{e['op']}:{e['outcome']}"] += 1
    embedded = sum(e["embedded"] or 0 for e in idx)
    reused = sum(e["reused"] or 0 for e in idx)
    return {
        "queries": len(rows),
        "users": len({r["user_id"] for r in rows if r["user_id"]}),
        "anonymous_queries": sum(1 for r in rows if not r["user_id"]),
        "by_interface": {k: dict(v) for k, v in sorted(by_iface.items())},
        "ask_abstention_rate": round(sum(1 for r in asks if r["abstained"]) / len(asks), 3) if asks else None,
        "degraded_rate": round(sum(1 for r in rows if r["degraded"]) / len(rows), 3) if rows else None,
        "latency_ms": {k: {"p50": _pct(v, 50), "p95": _pct(v, 95)} for k, v in sorted(lat.items())},
        "feedback": {
            "total": len(fb),
            "positive": sum(1 for f in fb if f["rating"] > 0),
            "negative": sum(1 for f in fb if f["rating"] < 0),
            "negative_by_reason": dict(sorted(reasons.items())),
            "coverage_of_asks": round(len({f["query_id"] for f in fb}) / len(asks), 3) if asks else None,
        },
        "index_ops": dict(sorted(index_ops.items())),
        "embeddings": {"computed": embedded, "reused": reused},
    }
