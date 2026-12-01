from __future__ import annotations

from catalog_ranking.lemma import lemmatize_tokens
from catalog_ranking.text import attrs_to_text, tokenize

STOPWORDS = frozenset({"на", "в", "во", "с", "со", "из", "для", "и", "к", "ко", "по", "от", "до"})


def lexical_tokens(text: str, *, lemmas: bool = True, drop_stop: bool = True) -> list[str]:
    toks = tokenize(text)
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if lemmas:
        toks = lemmatize_tokens(toks)
        if drop_stop:
            toks = [t for t in toks if t not in STOPWORDS]
    return toks


def field_document(row, field: str) -> str:
    if field == "attrs":
        return attrs_to_text(row)
    return str(row.get(field, "") or "")
