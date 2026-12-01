from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from catalog_ranking.lexicon import lexical_tokens


class CharTfidfRetriever:
    """char_wb n-grams on lightly normalized title-like text (morphology)."""

    def __init__(self, ngram_range: tuple[int, int] = (3, 5), max_features: int = 120_000) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._product_ids: list[str] = []

    def _prep(self, text: str, *, expand: bool) -> str:
        return " ".join(lexical_tokens(text, expand=expand))

    def fit(self, docs: Iterable[str], product_ids: Iterable[str]) -> None:
        ids = list(product_ids)
        prepared = [self._prep(d, expand=False) for d in docs]
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.ngram_range,
            min_df=2,
            max_features=self.max_features,
        )
        matrix = self._vectorizer.fit_transform(prepared)
        self._matrix = normalize(matrix)
        self._product_ids = ids

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._vectorizer is None or self._matrix is None:
            raise RuntimeError("call fit() before search()")
        q = self._vectorizer.transform([self._prep(query, expand=True)])
        q = normalize(q)
        scores = np.asarray((self._matrix @ q.T).todense()).ravel()
        k = min(k, len(self._product_ids))
        top_idx = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._product_ids[i], float(scores[i])) for i in top_idx]