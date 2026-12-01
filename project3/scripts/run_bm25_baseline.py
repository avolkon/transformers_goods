"""BM25 baseline: catalog docs -> test top-10 -> submissions/bm25/."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking import __version__  # noqa: E402
from catalog_ranking.config import (  # noqa: E402
    BM25_B,
    BM25_K1,
    DATA_DIR,
    RANDOM_SEED,
    TOP_K_SUBMIT,
)
from catalog_ranking.data import (  # noqa: E402
    catalog_id_set,
    load_catalog,
    load_test,
    load_train,
    parse_id_list,
    validate_data_contracts,
)
from catalog_ranking.metrics import mean_ndcg  # noqa: E402
from catalog_ranking.retrieval.bm25 import BM25Retriever  # noqa: E402
from catalog_ranking.submission import (  # noqa: E402
    product_ids_cell,
    publish_root_submission,
    validate_submission,
    write_meta,
    write_submission,
)
from catalog_ranking.text import build_catalog_docs, build_query_text  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

EXPERIMENT = "bm25"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BM25 IR baseline")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--experiment", type=str, default=EXPERIMENT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--k1", type=float, default=BM25_K1)
    parser.add_argument("--b", type=float, default=BM25_B)
    parser.add_argument("--top-k", type=int, default=TOP_K_SUBMIT)
    parser.add_argument("--title-repeat", type=int, default=1)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="also copy CSV to project3/baseline_submission.csv",
    )
    args = parser.parse_args(argv)
    experiment = args.experiment
    out_dir = args.out_dir or (ROOT / "submissions" / experiment)

    catalog = load_catalog(args.data_dir)
    train = load_train(args.data_dir)
    test = load_test(args.data_dir)
    summary = validate_data_contracts(catalog, train, test)
    catalog_ids = catalog_id_set(catalog)

    docs = build_catalog_docs(catalog, title_repeat=args.title_repeat)
    product_ids = catalog["product_id"].tolist()
    retriever = BM25Retriever(k1=args.k1, b=args.b)
    retriever.fit(docs, product_ids)

    train_queries = [build_query_text(q) for q in train["query"]]
    train_ranked = retriever.search_many(train_queries, k=args.top_k)
    train_relevant = [set(parse_id_list(r)) for r in train["relevant_ids"]]
    train_ndcg = mean_ndcg(train_ranked, train_relevant, k=args.top_k)
    logger.info("train NDCG@%s (all queries): %.4f", args.top_k, train_ndcg)

    test_queries = [build_query_text(q) for q in test["query"]]
    test_ranked = retriever.search_many(test_queries, k=args.top_k)

    submission = pd.DataFrame(
        {
            "id": test["id"],
            "product_ids": [product_ids_cell(row) for row in test_ranked],
        }
    )
    validate_submission(submission, test, catalog_ids, top_k=args.top_k)

    out_csv = out_dir / "submission.csv"
    digest = write_submission(submission, out_csv)
    root_copies = publish_root_submission(
        out_csv,
        ROOT,
        experiment,
        digest=digest,
        is_baseline=args.baseline,
    )
    meta = {
        "experiment": experiment,
        "version": __version__,
        "seed": args.seed,
        "method": "BM25Okapi",
        "bm25_k1": args.k1,
        "bm25_b": args.b,
        "title_repeat": args.title_repeat,
        "top_k": args.top_k,
        "doc_fields": ["title", "description", "subject", "category", "color/length/material"],
        "train_ndcg_at_10_all_queries": round(train_ndcg, 6),
        "data_summary": summary,
        "submission_path": str(out_csv.relative_to(ROOT)),
        "submission_sha256": digest,
        "root_copies": root_copies,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_meta(out_dir / "meta.json", meta)
    logger.info("wrote %s (%s bytes)", out_csv, out_csv.stat().st_size)
    logger.info("root copies: %s", root_copies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())