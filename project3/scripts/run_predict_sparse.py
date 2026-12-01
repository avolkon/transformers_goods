"""Write BM25F CV-best predictions. Not a Kaggle upload request."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import DATA_DIR, TOP_K_SUBMIT  # noqa: E402
from catalog_ranking.data import catalog_id_set, load_catalog, load_test, load_train, parse_id_list  # noqa: E402
from catalog_ranking.metrics import ranking_report  # noqa: E402
from catalog_ranking.preprocess import field_document, lexical_tokens  # noqa: E402
from catalog_ranking.retrieval.bm25f import BM25FRetriever  # noqa: E402
from catalog_ranking.submission import product_ids_cell, validate_submission, write_meta, write_submission  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def main() -> int:
    spec = json.loads((ROOT / "artifacts" / "best_sparse.json").read_text(encoding="utf-8"))
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    test = load_test(DATA_DIR)
    pids = catalog["product_id"].tolist()
    corpora = {
        field: [lexical_tokens(field_document(row, field)) for _, row in catalog.iterrows()]
        for field in ("title", "subject", "description", "attrs")
    }
    retr = BM25FRetriever(weights=spec["weights"], k1=spec["k1"], b=spec["b"])
    retr.fit_tokenized(corpora, pids)

    train_rank = [[pid for pid, _ in retr.search(q, k=TOP_K_SUBMIT)] for q in train["query"]]
    train_rel = [set(parse_id_list(x)) for x in train["relevant_ids"]]
    train_rep = ranking_report(train_rank, train_rel)
    logger.info("train-all metrics %s", train_rep)

    test_rank = [[pid for pid, _ in retr.search(q, k=TOP_K_SUBMIT)] for q in test["query"]]
    submission = pd.DataFrame(
        {"id": test["id"], "product_ids": [product_ids_cell(row) for row in test_rank]}
    )
    validate_submission(submission, test, catalog_id_set(catalog), top_k=TOP_K_SUBMIT)
    out_dir = ROOT / "submissions" / "bm25f_cvbest"
    digest = write_submission(submission, out_dir / "submission.csv")
    write_meta(
        out_dir / "meta.json",
        {
            "experiment": "bm25f_cvbest",
            "ready_for_kaggle": False,
            "note": "Prepared after CV; An decides upload. Not copied to submission_vN until approved.",
            "cv": spec["cv"],
            "train_all": train_rep,
            "weights": spec["weights"],
            "k1": spec["k1"],
            "b": spec["b"],
            "submission_sha256": digest,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    logger.info("wrote %s (not published to root numbered files)", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
