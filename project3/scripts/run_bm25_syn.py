"""v3: BM25 (title×3, stems, query synonyms) + char TF-IDF, RRF."""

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
from catalog_ranking.config import BM25_B, BM25_K1, DATA_DIR, RANDOM_SEED, TOP_K_SUBMIT  # noqa: E402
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
from catalog_ranking.retrieval.fusion import rrf_fuse  # noqa: E402
from catalog_ranking.retrieval.tfidf import CharTfidfRetriever  # noqa: E402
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

EXPERIMENT = "bm25_syn_rrf"
TITLE_REPEAT = 3
CANDIDATE_K = 200
RRF_K = 60


def title_docs(catalog: pd.DataFrame) -> list[str]:
    docs = []
    for _, row in catalog.iterrows():
        parts = [
            normalize_text(row.get("title", "")),
            normalize_text(row.get("subject", "")),
            attrs_to_text(row),
        ]
        docs.append(" ".join(p for p in parts if p))
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BM25 + synonyms + char TF-IDF RRF")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--experiment", type=str, default=EXPERIMENT)
    parser.add_argument("--k1", type=float, default=BM25_K1)
    parser.add_argument("--b", type=float, default=BM25_B)
    parser.add_argument("--top-k", type=int, default=TOP_K_SUBMIT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)

    catalog = load_catalog(args.data_dir)
    train = load_train(args.data_dir)
    test = load_test(args.data_dir)
    summary = validate_data_contracts(catalog, train, test)
    catalog_ids = catalog_id_set(catalog)
    product_ids = catalog["product_id"].tolist()

    bm25_docs = build_catalog_docs(catalog, title_repeat=TITLE_REPEAT)
    bm25 = BM25Retriever(k1=args.k1, b=args.b, lexical=True, expand_query=True)
    bm25.fit(bm25_docs, product_ids)

    char = CharTfidfRetriever()
    char.fit(title_docs(catalog), product_ids)

    def rank_queries(queries: list[str]) -> list[list[str]]:
        out = []
        for q in queries:
            bm = [pid for pid, _ in bm25.search(q, k=CANDIDATE_K)]
            ch = [pid for pid, _ in char.search(q, k=CANDIDATE_K)]
            out.append(rrf_fuse(bm, ch, k=RRF_K, top_n=args.top_k))
        return out

    train_q = train["query"].tolist()
    train_ranked = rank_queries(train_q)
    train_rel = [set(parse_id_list(r)) for r in train["relevant_ids"]]
    train_ndcg = mean_ndcg(train_ranked, train_rel, k=args.top_k)
    logger.info("train NDCG@%s (all queries): %.4f", args.top_k, train_ndcg)

    test_ranked = rank_queries(test["query"].tolist())
    submission = pd.DataFrame(
        {"id": test["id"], "product_ids": [product_ids_cell(row) for row in test_ranked]}
    )
    validate_submission(submission, test, catalog_ids, top_k=args.top_k)

    out_dir = ROOT / "submissions" / args.experiment
    out_csv = out_dir / "submission.csv"
    digest = write_submission(submission, out_csv)
    root_copies = publish_root_submission(out_csv, ROOT, args.experiment, digest=digest)
    meta = {
        "experiment": args.experiment,
        "version": __version__,
        "seed": args.seed,
        "method": "BM25 lexical+synonyms RRF char_wb(3-5)",
        "bm25_k1": args.k1,
        "bm25_b": args.b,
        "title_repeat": TITLE_REPEAT,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "train_ndcg_at_10_all_queries": round(train_ndcg, 6),
        "data_summary": summary,
        "submission_path": str(out_csv.relative_to(ROOT)),
        "submission_sha256": digest,
        "root_copies": root_copies,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_meta(out_dir / "meta.json", meta)
    logger.info("wrote %s root=%s train_ndcg=%.4f", out_csv, root_copies, train_ndcg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
