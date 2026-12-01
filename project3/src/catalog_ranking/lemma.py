from __future__ import annotations

from functools import lru_cache

from catalog_ranking.text import normalize_text

_ANALYZER = None


def _morph():
    global _ANALYZER
    if _ANALYZER is None:
        import pymorphy3

        _ANALYZER = pymorphy3.MorphAnalyzer()
    return _ANALYZER


@lru_cache(maxsize=200_000)
def lemmatize_token(token: str) -> str:
    token = normalize_text(token)
    if not token:
        return token
    parsed = _morph().parse(token)
    if not parsed:
        return token
    return normalize_text(parsed[0].normal_form)


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    return [lemmatize_token(t) for t in tokens if t]
