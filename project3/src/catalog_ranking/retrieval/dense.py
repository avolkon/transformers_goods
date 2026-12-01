from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from catalog_ranking.text import normalize_text

MODEL_NAME = "intfloat/multilingual-e5-small"


def _passage(text: str) -> str:
    return "passage: " + normalize_text(text)


def _query(text: str) -> str:
    return "query: " + normalize_text(text)


class E5Retriever:
    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._emb: np.ndarray | None = None
        self._product_ids: list[str] = []

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(
        self,
        docs: Iterable[str],
        product_ids: Iterable[str],
        cache_path: Path | None = None,
    ) -> None:
        self._product_ids = list(product_ids)
        texts = [_passage(d) for d in docs]
        if cache_path is not None and cache_path.is_file():
            packed = np.load(cache_path)
            self._emb = packed["emb"]
            if len(self._emb) != len(self._product_ids):
                raise ValueError("embedding cache size mismatch")
            return
        model = self._load_model()
        self._emb = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, emb=self._emb)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._emb is None:
            raise RuntimeError("call fit() before search()")
        model = self._load_model()
        q = model.encode(
            [_query(query)],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)[0]
        scores = self._emb @ q
        k = min(k, len(self._product_ids))
        top_idx = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._product_ids[i], float(scores[i])) for i in top_idx]
