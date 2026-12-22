"""Cross-encoder reranking.

``CrossEncoderReranker`` wraps a sentence-transformers CrossEncoder (default
``cross-encoder/ms-marco-MiniLM-L-6-v2``; ``BAAI/bge-reranker-base`` also works
but was clearly slower on a laptop CPU) and returns sigmoid scores in [0, 1].
``LexicalReranker`` is a dependency-free fake for tests/CI.

``passage_inputs`` decides what the model reads for one chunk. By default that is the passage
alone, cut off at 512 tokens, which loses the end of roughly a third of the chunks. With
``split_long``, long chunks are scored as two overlapping halves and keep the better score
(MaxP, Dai & Callan 2019); ``add_context`` puts the paper title and section in front.
"""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are does do how is in of on or the to what when which why with".split())


SPLIT_ABOVE_WORDS = 180
OVERLAP_WORDS = 20


def split_halves(text: str) -> list[str]:
    """The text itself, or two halves that share ``2 * OVERLAP_WORDS`` words around the middle."""
    words = text.split()
    if len(words) <= SPLIT_ABOVE_WORDS:
        return [text]
    mid = len(words) // 2
    return [" ".join(words[: mid + OVERLAP_WORDS]), " ".join(words[mid - OVERLAP_WORDS:])]


def passage_inputs(title: str, section: str, text: str, *, add_context: bool, split_long: bool) -> list[str]:
    parts = split_halves(text) if split_long else [text]
    return [f"{title}\n{section}\n{p}" for p in parts] if add_context else parts


def score_hits(reranker, query: str, hits, *, add_context: bool, split_long: bool) -> list[float]:
    """One score per hit: the best score among its inputs. All inputs go to the model in one call."""
    texts, owner = [], []
    for i, h in enumerate(hits):
        for t in passage_inputs(h.title, h.section, h.text, add_context=add_context, split_long=split_long):
            texts.append(t)
            owner.append(i)
    best = [float("-inf")] * len(hits)
    for i, s in zip(owner, reranker.score(query, texts)):
        best[i] = max(best[i], float(s))
    return best


class LexicalReranker:
    """Fraction of (non-stopword) query terms present in the passage."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(_TOKEN_RE.findall(query.lower())) - _STOP
        out = []
        for t in texts:
            toks = set(_TOKEN_RE.findall(t.lower()))
            out.append(len(q & toks) / len(q) if q else 0.0)
        return out


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512):
        import inspect

        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")
        # Always ask for raw logits: some models apply a sigmoid by default and others don't,
        # and that can't be told reliably from the values. Older releases name the argument activation_fct.
        params = inspect.signature(self.model.predict).parameters
        self._raw = {"activation_fn" if "activation_fn" in params else "activation_fct": Identity()}

    def score(self, query: str, texts: list[str]) -> list[float]:
        raw = self.model.predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False, **self._raw)
        return [1.0 / (1.0 + math.exp(-float(v))) for v in raw]


def build_reranker():
    from ..config import get_settings

    r = get_settings().reranker
    if r.provider == "lexical":
        return LexicalReranker()
    if r.provider == "cross-encoder":
        return CrossEncoderReranker(r.model_name, max_length=r.max_length)
    raise ValueError(f"unknown reranker provider: {r.provider}")
