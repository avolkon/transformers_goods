"""v3: BM25 title×3 (query stopwords) + multilingual-e5-small, pick best fusion."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking import __version__  # noqa: E402
from catalog_ranking.config import BM25_B, BM25_K1, DATA_DIR, MODELS_DIR, RANDOM_SEED, TOP_K_SUBMIT  # noqa: E402
from catalog_ranking.data import (  # noqa: E402
    catalog_id_set,
    load_catalog,
    load_test,
    load_train,
    parse_id_list,
    validate_data_contracts,
)
from catalog_ranking.lexicon import query_bm25_tokens  # noqa: E402
from catalog_ranking.metrics import mean_ndcg  # noqa: E402
from catalog_ranking.retrieval.bm25 import BM25Retriever  # noqa: E402
from catalog_ranking.retrieval.dense import E5Retriever, MODEL_NAME  # noqa: E402
from catalog_ranking.retrieval.fusion import rrf_fuse  # noqa: E402
from catalog_ranking.submission import (  # noqa: E402
    product_ids_cell,
    publish_root_submission,
    validate_submission,
    write_meta,
    write_submission,
)
from catalog_ranking.text import attrs_to_text, build_catalog_docs, normalize_text  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

EXPERIMENT = "hybrid_e5s"
TITLE_REPEAT = 3
CANDIDATE_K = 200
RRF_K = 60


def dense_docs(catalog: pd.DataFrame) -> list[str]:
    docs = []
    for _, row in catalog.iterrows():
        parts = [
            normalize_text(row.get("title", "")),
            normalize_text(row.get("subject", "")),
            attrs_to_text(row),
        ]
        docs.append(" ".join(p for p in parts if p))
    return docs


def ids_only(hits: list[tuple[str, float]]) -> list[str]:
    return [pid for pid, _ in hits]


def main() -> int:
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    test = load_test(DATA_DIR)
    summary = validate_data_contracts(catalog, train, test)
    catalog_ids = catalog_id_set(catalog)
    product_ids = catalog["product_id"].tolist()

    bm25 = BM25Retriever(k1=BM25_K1, b=BM25_B)
    bm25.fit(build_catalog_docs(catalog, title_repeat=TITLE_REPEAT), product_ids)

    dense = E5Retriever()
    cache = MODELS_DIR / "e5_small_title_subject.npz"
    dense.fit(dense_docs(catalog), product_ids, cache_path=cache)

    train_q = train["query"].tolist()
    train_rel = [set(parse_id_list(r)) for r in train["relevant_ids"]]

    def bm25_rank(q: str, k: int) -> list[str]:
        return ids_only(bm25.search_tokens(query_bm25_tokens(q), k=k))

    def pack(queries: list[str]) -> dict[str, list[list[str]]]:
        bm, de, rrf = [], [], []
        for q in queries:
            b = bm25_rank(q, CANDIDATE_K)
            d = ids_only(dense.search(q, k=CANDIDATE_K))
            bm.append(b[:TOP_K_SUBMIT])
            de.append(d[:TOP_K_SUBMIT])
            rrf.append(rrf_fuse(b, d, k=RRF_K, top_n=TOP_K_SUBMIT))
        return {"bm25_sw": bm, "e5": de, "rrf": rrf}

    train_pack = pack(train_q)
    scores = {name: mean_ndcg(rows, train_rel, k=TOP_K_SUBMIT) for name, rows in train_pack.items()}
    best = max(scores, key=scores.get)
    logger.info("train NDCG@10 %s; best=%s", json.dumps(scores), best)

    test_pack = pack(test["query"].tolist())
    chosen = test_pack[best]
    submission = pd.DataFrame(
        {"id": test["id"], "product_ids": [product_ids_cell(row) for row in chosen]}
    )
    validate_submission(submission, test, catalog_ids, top_k=TOP_K_SUBMIT)

    out_dir = ROOT / "submissions" / EXPERIMENT
    out_csv = out_dir / "submission.csv"
    digest = write_submission(submission, out_csv)
    root_copies = publish_root_submission(out_csv, ROOT, EXPERIMENT, digest=digest)
    meta = {
        "experiment": EXPERIMENT,
        "version": __version__,
        "seed": RANDOM_SEED,
        "method": f"{best} (BM25 title×3 stopwords + {MODEL_NAME})",
        "title_repeat": TITLE_REPEAT,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "train_ndcg_by_variant": {k: round(v, 6) for k, v in scores.items()},
        "selected_variant": best,
        "train_ndcg_at_10_all_queries": round(scores[best], 6),
        "data_summary": summary,
        "submission_path": str(out_csv.relative_to(ROOT)),
        "submission_sha256": digest,
        "root_copies": root_copies,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_meta(out_dir / "meta.json", meta)
    logger.info("wrote %s root=%s", out_csv, root_copies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
