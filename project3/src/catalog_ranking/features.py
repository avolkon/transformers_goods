from __future__ import annotations

import numpy as np
import pandas as pd

from catalog_ranking.overlap import field_texts, overlap_share, token_set
from catalog_ranking.text import parse_attr_json


FEATURE_NAMES = [
    "bm25f",
    "dense",
    "ov_title",
    "ov_subject",
    "ov_desc",
    "ov_attrs",
    "color_hit",
    "material_hit",
    "length_hit",
]


def query_attr_tokens(query: str) -> set[str]:
    return token_set(query, lemmas=True)


def pair_features(
    query: str,
    product_row: pd.Series,
    *,
    bm25f_score: float,
    dense_score: float,
) -> list[float]:
    q = query_attr_tokens(query)
    fields = field_texts(product_row)
    color = set(parse_attr_json(product_row.get("color", "")))
    material = set(parse_attr_json(product_row.get("material", "")))
    length = set(parse_attr_json(product_row.get("length", "")))
    q_raw = token_set(query, lemmas=True)
    return [
        float(bm25f_score),
        float(dense_score),
        overlap_share(q, token_set(fields["title"], lemmas=True)),
        overlap_share(q, token_set(fields["subject"], lemmas=True)),
        overlap_share(q, token_set(fields["description"], lemmas=True)),
        overlap_share(q, token_set(fields["attrs"], lemmas=True)),
        float(len(q_raw & color) > 0),
        float(len(q_raw & material) > 0),
        float(len(q_raw & length) > 0),
    ]
