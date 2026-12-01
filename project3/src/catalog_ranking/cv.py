from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

from catalog_ranking.config import N_FOLDS, N_REPEATS, RANDOM_SEED, TOP_K_SUBMIT
from catalog_ranking.metrics import ranking_report


def query_folds(
    n_queries: int,
    *,
    n_splits: int = N_FOLDS,
    n_repeats: int = N_REPEATS,
    seed: int = RANDOM_SEED,
) -> RepeatedKFold:
    return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)


def evaluate_on_queries(
    queries: Sequence[str],
    relevants: Sequence[set[str]],
    rank_fn: Callable[[str, int], list[str]],
    *,
    k: int = TOP_K_SUBMIT,
) -> dict[str, float]:
    ranked = [rank_fn(q, k) for q in queries]
    return ranking_report(ranked, relevants, k=k)


def repeated_query_cv(
    queries: Sequence[str],
    relevants: Sequence[set[str]],
    rank_fn: Callable[[str, int], list[str]],
    *,
    n_splits: int = N_FOLDS,
    n_repeats: int = N_REPEATS,
    seed: int = RANDOM_SEED,
    k: int = TOP_K_SUBMIT,
) -> dict[str, float]:
    """For retrievers that do not fit on relevant_ids, folds only average the metric."""
    splitter = query_folds(len(queries), n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    idx = np.arange(len(queries))
    fold_rows: list[dict[str, float]] = []
    for _, val_idx in splitter.split(idx):
        q = [queries[i] for i in val_idx]
        r = [relevants[i] for i in val_idx]
        fold_rows.append(evaluate_on_queries(q, r, rank_fn, k=k))
    frame = pd.DataFrame(fold_rows)
    out: dict[str, float] = {}
    for col in frame.columns:
        out[f"{col}_mean"] = float(frame[col].mean())
        out[f"{col}_std"] = float(frame[col].std(ddof=1)) if len(frame) > 1 else 0.0
    return out


def append_experiment_row(path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if path.is_file():
        prev = pd.read_csv(path)
        frame = pd.concat([prev, frame], ignore_index=True)
    frame.to_csv(path, index=False)
