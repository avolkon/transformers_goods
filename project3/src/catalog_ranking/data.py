from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

from catalog_ranking.text import build_query_text

logger = logging.getLogger(__name__)

CATALOG_COLS = {
    "product_id",
    "title",
    "description",
    "shop_name",
    "subject",
    "category",
    "color",
    "length",
    "material",
    "price",
    "first_photo_url",
}
TRAIN_COLS = {"id", "query", "relevant_ids"}
TEST_COLS = {"id", "query"}
SAMPLE_COLS = {"id", "product_ids"}

EXPECTED_CATALOG_ROWS = 35247
EXPECTED_TRAIN_ROWS = 58
EXPECTED_TEST_ROWS = 137


def parse_id_list(cell: object) -> list[str]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    raw = str(cell).strip()
    if not raw:
        return []
    return [tok for tok in raw.split() if tok]


def format_product_ids(product_ids: Iterable[str]) -> str:
    return " ".join(product_ids)


def load_catalog(data_dir: Path) -> pd.DataFrame:
    catalog = pd.read_csv(data_dir / "catalog.csv", dtype=str, keep_default_na=False)
    missing = CATALOG_COLS - set(catalog.columns)
    if missing:
        raise ValueError(f"catalog.csv missing columns: {sorted(missing)}")
    if catalog["product_id"].duplicated().any():
        dupes = int(catalog["product_id"].duplicated().sum())
        raise ValueError(f"catalog.product_id has duplicates: {dupes}")
    if len(catalog) != EXPECTED_CATALOG_ROWS:
        logger.warning(
            "catalog row count %s != expected %s",
            len(catalog),
            EXPECTED_CATALOG_ROWS,
        )
    return catalog


def load_train(data_dir: Path) -> pd.DataFrame:
    train = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    missing = TRAIN_COLS - set(train.columns)
    if missing:
        raise ValueError(f"train.csv missing columns: {sorted(missing)}")
    if len(train) != EXPECTED_TRAIN_ROWS:
        logger.warning("train row count %s != expected %s", len(train), EXPECTED_TRAIN_ROWS)
    return train


def load_test(data_dir: Path) -> pd.DataFrame:
    test = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    missing = TEST_COLS - set(test.columns)
    if missing:
        raise ValueError(f"test.csv missing columns: {sorted(missing)}")
    if len(test) != EXPECTED_TEST_ROWS:
        logger.warning("test row count %s != expected %s", len(test), EXPECTED_TEST_ROWS)
    return test


def load_sample(data_dir: Path) -> pd.DataFrame:
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype=str, keep_default_na=False)
    missing = SAMPLE_COLS - set(sample.columns)
    if missing:
        raise ValueError(f"sample_submission.csv missing columns: {sorted(missing)}")
    return sample


def catalog_id_set(catalog: pd.DataFrame) -> set[str]:
    return set(catalog["product_id"])


def validate_data_contracts(
    catalog: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, object]:
    catalog_ids = catalog_id_set(catalog)
    bad_relevant = 0
    for raw in train["relevant_ids"]:
        ids = parse_id_list(raw)
        if any(pid not in catalog_ids for pid in ids):
            bad_relevant += 1
    if bad_relevant:
        raise ValueError(f"train rows with relevant_ids outside catalog: {bad_relevant}")

    train_q = {build_query_text(q) for q in train["query"]}
    test_q = {build_query_text(q) for q in test["query"]}
    overlap = train_q & test_q
    logger.info(
        "queries normalized train=%s test=%s overlap=%s",
        len(train_q),
        len(test_q),
        len(overlap),
    )
    if overlap:
        logger.warning("normalized query overlap train∩test: %s", sorted(list(overlap))[:5])

    overlap_id = set(train["id"]) & set(test["id"])
    if overlap_id:
        raise ValueError(f"train/test id overlap: {len(overlap_id)}")

    rel_counts = [len(parse_id_list(r)) for r in train["relevant_ids"]]
    summary = {
        "catalog_rows": len(catalog),
        "train_rows": len(train),
        "test_rows": len(test),
        "query_overlap_norm": len(overlap),
        "relevant_per_query_mean": round(sum(rel_counts) / len(rel_counts), 3),
        "relevant_per_query_max": max(rel_counts) if rel_counts else 0,
    }
    logger.info("data contracts ok: %s", summary)
    return summary