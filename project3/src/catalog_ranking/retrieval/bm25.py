from __future__ import annotations

from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from catalog_ranking.lexicon import lexical_tokens
from catalog_ranking.text import tokenize


class BM25Retriever:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        lexical: bool = False,
        expand_query: bool = False,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.lexical = lexical
        self.expand_query = expand_query
        self._bm25: BM25Okapi | None = None
        self._product_ids: list[str] = []

    def _tokens(self, text: str, *, expand: bool) -> list[str]:
        if self.lexical:
            return lexical_tokens(text, expand=expand)
        return tokenize(text)

    def fit(self, docs: Iterable[str], product_ids: Iterable[str]) -> None:
        ids = list(product_ids)
        corpus = [self._tokens(d, expand=False) for d in docs]
        if len(ids) != len(corpus):
            raise ValueError("product_ids length must match docs")
        self._product_ids = ids
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError("call fit() before search()")
        tokens = self._tokens(query, expand=self.expand_query)
        return self.search_tokens(tokens, k)

    def search_tokens(self, tokens: list[str], k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError("call fit() before search()")
        if not tokens:
            scores = np.zeros(len(self._product_ids))
        else:
            scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        k = min(k, len(self._product_ids))
        if k <= 0:
            return []
        top_idx = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._product_ids[i], float(scores[i])) for i in top_idx]

    def search_many(self, queries: Iterable[str], k: int) -> list[list[str]]:
        return [ [pid for pid, _ in self.search(q, k)] for q in queries ]