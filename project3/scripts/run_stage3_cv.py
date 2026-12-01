"""Step 3: hybrid RRF (BM25F + e5) and LightGBM LTR on query folds. No cross-encoder."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CANDIDATE_K,
    DATA_DIR,
    MODELS_DIR,
    N_FOLDS,
    N_REPEATS,
    RANDOM_SEED,
    RRF_K,
    TOP_K_SUBMIT,
)
from catalog_ranking.cv import append_experiment_row, query_folds  # noqa: E402
from catalog_ranking.metrics import ranking_report  # noqa: E402
from catalog_ranking.data import load_catalog, load_train, parse_id_list  # noqa: E402
from catalog_ranking.features import FEATURE_NAMES, pair_features  # noqa: E402
from catalog_ranking.preprocess import field_document, lexical_tokens  # noqa: E402
from catalog_ranking.retrieval.bm25f import BM25FRetriever  # noqa: E402
from catalog_ranking.retrieval.dense import E5Retriever  # noqa: E402
from catalog_ranking.retrieval.fusion import rrf_fuse  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

EXP_PATH = ARTIFACTS_DIR / "experiments.csv"


def load_best_sparse() -> dict:
    return json.loads((ARTIFACTS_DIR / "best_sparse.json").read_text(encoding="utf-8"))


def log_cv(name: str, rows: list[dict], extra: dict) -> dict[str, float]:
    frame = pd.DataFrame(rows)
    out = {}
    for col in frame.columns:
        out[f"{col}_mean"] = float(frame[col].mean())
        out[f"{col}_std"] = float(frame[col].std(ddof=1)) if len(frame) > 1 else 0.0
    append_experiment_row(
        EXP_PATH,
        {"experiment": name, **out, "hyperparams": json.dumps(extra, ensure_ascii=False)},
    )
    logger.info("%s ndcg@10=%s ± %s", name, out.get("ndcg@10_mean"), out.get("ndcg@10_std"))
    return out


def main() -> int:
    spec = load_best_sparse()
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    pids = catalog["product_id"].tolist()
    catalog_ix = catalog.set_index("product_id", drop=False)
    queries = train["query"].tolist()
    relevants = [set(parse_id_list(x)) for x in train["relevant_ids"]]

    corpora = {
        field: [lexical_tokens(field_document(row, field)) for _, row in catalog.iterrows()]
        for field in ("title", "subject", "description", "attrs")
    }
    bm25f = BM25FRetriever(
        weights=spec["weights"],
        k1=spec["k1"],
        b=spec["b"],
        lemmas=True,
        drop_stop=True,
    )
    bm25f.fit_tokenized(corpora, pids)

    dense = E5Retriever()
    dense.fit(
        [
            " ".join(
                [
                    str(row.get("title", "")),
                    str(row.get("subject", "")),
                    field_document(row, "attrs"),
                ]
            )
            for _, row in catalog.iterrows()
        ],
        pids,
        cache_path=MODELS_DIR / "e5_small_title_subject.npz",
    )

    splitter = query_folds(len(queries), n_splits=N_FOLDS, n_repeats=N_REPEATS, seed=RANDOM_SEED)
    idx = np.arange(len(queries))

    rrf_rows = []
    ltr_rows = []
    import lightgbm as lgb

    for fold_i, (tr_idx, va_idx) in enumerate(splitter.split(idx)):
        def rrf_rank(q: str) -> list[str]:
            b = [pid for pid, _ in bm25f.search(q, k=CANDIDATE_K)]
            d = [pid for pid, _ in dense.search(q, k=CANDIDATE_K)]
            return rrf_fuse(b, d, k=RRF_K, top_n=TOP_K_SUBMIT)

        rrf_pred = [rrf_rank(queries[i]) for i in va_idx]
        rrf_rows.append(ranking_report(rrf_pred, [relevants[i] for i in va_idx], k=TOP_K_SUBMIT))

        X_tr, y_tr, g_tr = [], [], []
        for i in tr_idx:
            q = queries[i]
            rel = relevants[i]
            b_hits = bm25f.search(q, k=CANDIDATE_K)
            d_map = {pid: sc for pid, sc in dense.search(q, k=CANDIDATE_K)}
            cand = []
            seen = set()
            for pid, sc in b_hits:
                seen.add(pid)
                cand.append((pid, sc, d_map.get(pid, 0.0)))
            for pid, sc in d_map.items():
                if pid not in seen:
                    cand.append((pid, 0.0, sc))
            g_tr.append(len(cand))
            for pid, bsc, dsc in cand:
                row = catalog_ix.loc[pid]
                X_tr.append(pair_features(q, row, bm25f_score=bsc, dense_score=dsc))
                y_tr.append(1 if pid in rel else 0)

        dtrain = lgb.Dataset(
            np.asarray(X_tr, dtype=np.float32),
            label=np.asarray(y_tr, dtype=np.float32),
            group=g_tr,
            feature_name=FEATURE_NAMES,
            free_raw_data=False,
        )
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "verbosity": -1,
            "seed": RANDOM_SEED,
        }
        booster = lgb.train(params, dtrain, num_boost_round=80)

        ltr_pred = []
        for i in va_idx:
            q = queries[i]
            b_hits = bm25f.search(q, k=CANDIDATE_K)
            d_map = {pid: sc for pid, sc in dense.search(q, k=CANDIDATE_K)}
            cand = []
            seen = set()
            for pid, sc in b_hits:
                seen.add(pid)
                cand.append((pid, sc, d_map.get(pid, 0.0)))
            for pid, sc in d_map.items():
                if pid not in seen:
                    cand.append((pid, 0.0, sc))
            feats = np.asarray(
                [
                    pair_features(q, catalog_ix.loc[pid], bm25f_score=bsc, dense_score=dsc)
                    for pid, bsc, dsc in cand
                ],
                dtype=np.float32,
            )
            scores = booster.predict(feats)
            order = np.argsort(-scores)[:TOP_K_SUBMIT]
            ltr_pred.append([cand[j][0] for j in order])
        ltr_rows.append(ranking_report(ltr_pred, [relevants[i] for i in va_idx], k=TOP_K_SUBMIT))
        logger.info("fold %s rrf=%s ltr=%s", fold_i, rrf_rows[-1]["ndcg@10"], ltr_rows[-1]["ndcg@10"])

    log_cv("hybrid_rrf_bm25f_e5", rrf_rows, {"rrf_k": RRF_K, "candidate_k": CANDIDATE_K})
    log_cv("ltr_lgbm_lambdarank", ltr_rows, {"num_boost_round": 80, "min_data_in_leaf": 20})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
