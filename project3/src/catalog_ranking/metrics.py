from __future__ import annotations

import math
from typing import Iterable


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    """Binary NDCG@k; None if no relevant items (query excluded from mean)."""
    if not relevant:
        return None
    dcg = 0.0
    for i, pid in enumerate(ranked[:k]):
        if pid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(j + 2) for j in range(n_rel))
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    hits = sum(1 for pid in ranked[:k] if pid in relevant)
    return hits / len(relevant)


def average_precision_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    hits = 0
    total = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            hits += 1
            total += hits / i
    denom = min(k, len(relevant))
    if denom == 0:
        return 0.0
    return total / denom


def per_query_metrics(
    ranked: list[str],
    relevant: set[str],
    k: int = 10,
) -> dict[str, float | None]:
    return {
        "ndcg": ndcg_at_k(ranked, relevant, k=k),
        "mrr": mrr_at_k(ranked, relevant, k=k),
        "recall": recall_at_k(ranked, relevant, k=k),
        "map": average_precision_at_k(ranked, relevant, k=k),
    }


def mean_metric(
    ranked_lists: Iterable[list[str]],
    relevants: Iterable[set[str]],
    fn,
    k: int = 10,
) -> float:
    scores: list[float] = []
    for ranked, rel in zip(ranked_lists, relevants, strict=True):
        v = fn(ranked, rel, k=k)
        if v is not None:
            scores.append(v)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def ranking_report(
    ranked_lists: Iterable[list[str]],
    relevants: Iterable[set[str]],
    k: int = 10,
) -> dict[str, float]:
    ranked_lists = list(ranked_lists)
    relevants = list(relevants)
    return {
        f"ndcg@{k}": mean_metric(ranked_lists, relevants, ndcg_at_k, k=k),
        f"mrr@{k}": mean_metric(ranked_lists, relevants, mrr_at_k, k=k),
        f"recall@{k}": mean_metric(ranked_lists, relevants, recall_at_k, k=k),
        f"map@{k}": mean_metric(ranked_lists, relevants, average_precision_at_k, k=k),
    }


def mean_ndcg(
    ranked_lists: Iterable[list[str]],
    relevants: Iterable[set[str]],
    k: int = 10,
) -> float:
    return mean_metric(ranked_lists, relevants, ndcg_at_k, k=k)
