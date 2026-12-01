from __future__ import annotations

from catalog_ranking.lemma import lemmatize_tokens
from catalog_ranking.text import attrs_to_text, tokenize


def token_set(text: str, *, lemmas: bool) -> set[str]:
    toks = tokenize(text)
    if lemmas:
        toks = lemmatize_tokens(toks)
    return {t for t in toks if t}


def field_texts(row) -> dict[str, str]:
    return {
        "title": str(row.get("title", "")),
        "description": str(row.get("description", "")),
        "subject": str(row.get("subject", "")),
        "category": str(row.get("category", "")),
        "attrs": attrs_to_text(row),
    }


def overlap_share(query_tokens: set[str], field_tokens: set[str]) -> float:
    if not query_tokens:
        return 0.0
    return len(query_tokens & field_tokens) / len(query_tokens)
