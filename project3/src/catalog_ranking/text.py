from __future__ import annotations

import json
import re
import pandas as pd

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).replace("ё", "е").replace("Ё", "Е").lower().strip()
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    return text.split()


def parse_attr_json(cell: object) -> list[str]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    raw = str(cell).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [normalize_text(raw)] if raw else []
    if not isinstance(data, list):
        return []
    return [normalize_text(x) for x in data if str(x).strip()]


def attrs_to_text(row: pd.Series) -> str:
    parts: list[str] = []
    for col in ("color", "length", "material"):
        parts.extend(parse_attr_json(row.get(col, "")))
    return " ".join(parts)


def build_catalog_doc(row: pd.Series, *, title_repeat: int = 1) -> str:
    title = normalize_text(row.get("title", ""))
    n = max(1, int(title_repeat))
    parts = [title] * n + [
        normalize_text(row.get("description", "")),
        normalize_text(row.get("subject", "")),
        normalize_text(row.get("category", "")),
        attrs_to_text(row),
    ]
    return " ".join(p for p in parts if p)


def build_catalog_docs(catalog: pd.DataFrame, *, title_repeat: int = 1) -> list[str]:
    return [build_catalog_doc(row, title_repeat=title_repeat) for _, row in catalog.iterrows()]


def build_query_text(query: str) -> str:
    return normalize_text(query)