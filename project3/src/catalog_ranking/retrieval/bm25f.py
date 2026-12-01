from __future__ import annotations

from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from catalog_ranking.preprocess import field_document, lexical_tokens

DEFAULT_WEIGHTS = {
    "title": 3.0,
    "subject": 2.0,
    "description": 0.5,
    "attrs": 1.0,
}


class BM25FRetriever:
    """Per-field BM25 with linear combination (BM25F-style)."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        lemmas: bool = True,
        drop_stop: bool = True,
    ) -> None:
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.k1 = k1
        self.b = b
        self.lemmas = lemmas
        self.drop_stop = drop_stop
        self._fields: dict[str, BM25Okapi] = {}
        self._product_ids: list[str] = []

    def _tok(self, text: str) -> list[str]:
        return lexical_tokens(text, lemmas=self.lemmas, drop_stop=self.drop_stop)

    def fit_tokenized(self, field_corpora: dict[str, list[list[str]]], product_ids: Iterable[str]) -> None:
        self._product_ids = list(product_ids)
        self._fields = {}
        for field, weight in self.weights.items():
            if weight <= 0:
                continue
            corpus = field_corpora[field]
            if len(corpus) != len(self._product_ids):
                raise ValueError(f"{field} corpus size mismatch")
            self._fields[field] = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def fit(self, catalog, product_ids: Iterable[str]) -> None:
        corpora = {
            field: [self._tok(field_document(row, field)) for _, row in catalog.iterrows()]
            for field, weight in self.weights.items()
            if weight > 0
        }
        self.fit_tokenized(corpora, product_ids)

    def score_query(self, query: str) -> np.ndarray:
        tokens = self._tok(query)
        scores = np.zeros(len(self._product_ids), dtype=np.float64)
        if not tokens:
            return scores
        for field, model in self._fields.items():
            scores += self.weights[field] * np.asarray(model.get_scores(tokens), dtype=np.float64)
        return scores

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.score_query(query)
        k = min(k, len(self._product_ids))
        top_idx = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._product_ids[i], float(scores[i])) for i in top_idx]
