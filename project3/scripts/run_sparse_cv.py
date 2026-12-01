"""Step 2: v1/v2 vs BM25F+lemmas on repeated query CV. Grid weights on CV mean NDCG@10."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import (  # noqa: E402
    ARTIFACTS_DIR,
    BM25_B,
    BM25_K1,
    DATA_DIR,
    N_FOLDS,
    N_REPEATS,
    RANDOM_SEED,
    TOP_K_SUBMIT,
)
from catalog_ranking.cv import append_experiment_row, repeated_query_cv  # noqa: E402
from catalog_ranking.data import load_catalog, load_train, parse_id_list  # noqa: E402
from catalog_ranking.retrieval.bm25 import BM25Retriever  # noqa: E402
from catalog_ranking.preprocess import field_document, lexical_tokens  # noqa: E402
from catalog_ranking.retrieval.bm25f import BM25FRetriever  # noqa: E402
from catalog_ranking.text import build_catalog_docs  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

EXP_PATH = ARTIFACTS_DIR / "experiments.csv"


def rank_fn_from(retriever, k_default: int = TOP_K_SUBMIT):
    def _rank(query: str, k: int) -> list[str]:
        return [pid for pid, _ in retriever.search(query, k=k or k_default)]

    return _rank


def log_row(name: str, cv: dict[str, float], extra: dict | None = None) -> None:
    row = {
        "experiment": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **cv,
        "hyperparams": json.dumps(extra or {}, ensure_ascii=False),
    }
    append_experiment_row(EXP_PATH, row)
    logger.info("%s ndcg@10=%s ± %s", name, cv.get("ndcg@10_mean"), cv.get("ndcg@10_std"))


def main() -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if EXP_PATH.is_file():
        EXP_PATH.unlink()
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    pids = catalog["product_id"].tolist()
    queries = train["query"].tolist()
    relevants = [set(parse_id_list(x)) for x in train["relevant_ids"]]
    cv_kw = dict(n_splits=N_FOLDS, n_repeats=N_REPEATS, seed=RANDOM_SEED, k=TOP_K_SUBMIT)

    v1 = BM25Retriever(k1=BM25_K1, b=BM25_B)
    v1.fit(build_catalog_docs(catalog, title_repeat=1), pids)
    log_row("bm25_v1_flat", repeated_query_cv(queries, relevants, rank_fn_from(v1), **cv_kw), {"title_repeat": 1})

    v2 = BM25Retriever(k1=BM25_K1, b=BM25_B)
    v2.fit(build_catalog_docs(catalog, title_repeat=3), pids)
    log_row("bm25_v2_title3", repeated_query_cv(queries, relevants, rank_fn_from(v2), **cv_kw), {"title_repeat": 3})

    corpora = {
        field: [lexical_tokens(field_document(row, field)) for _, row in catalog.iterrows()]
        for field in ("title", "subject", "description", "attrs")
    }
    logger.info("catalog fields tokenized+lemmatized")

    grid = []
    for title_w in (2.0, 3.0, 4.0):
        for subj_w in (1.0, 2.0, 3.0):
            for desc_w in (0.0, 0.5):
                grid.append({"title": title_w, "subject": subj_w, "description": desc_w, "attrs": 1.0})

    best = None
    best_mean = -1.0
    for weights in grid:
        retr = BM25FRetriever(weights=weights, k1=BM25_K1, b=BM25_B, lemmas=True, drop_stop=True)
        retr.fit_tokenized(corpora, pids)
        cv = repeated_query_cv(queries, relevants, rank_fn_from(retr), **cv_kw)
        name = f"bm25f_t{weights['title']:g}_s{weights['subject']:g}_d{weights['description']:g}"
        log_row(name, cv, {"weights": weights, "lemmas": True, "k1" : BM25_K1, "b": BM25_B})
        if cv["ndcg@10_mean"] > best_mean:
            best_mean = cv["ndcg@10_mean"]
            best = (weights, cv, retr)

    assert best is not None
    weights, cv, retr = best
    for k1 in (1.2, 1.5, 1.8):
        for b in (0.5, 0.75):
            if k1 == BM25_K1 and b == BM25_B:
                continue
            tuned = BM25FRetriever(weights=weights, k1=k1, b=b, lemmas=True, drop_stop=True)
            tuned.fit_tokenized(corpora, pids)
            tcv = repeated_query_cv(queries, relevants, rank_fn_from(tuned), **cv_kw)
            log_row(
                f"bm25f_bestw_k1{k1}_b{b}",
                tcv,
                {"weights": weights, "k1": k1, "b": b, "lemmas": True},
            )
            if tcv["ndcg@10_mean"] > best_mean:
                best_mean = tcv["ndcg@10_mean"]
                best = (weights, tcv, tuned)
                retr = tuned
                cv = tcv

    (ARTIFACTS_DIR / "best_sparse.json").write_text(
        json.dumps({"weights": best[0], "cv": best[1]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("best sparse NDCG@10_mean=%.4f weights=%s", best_mean, best[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
