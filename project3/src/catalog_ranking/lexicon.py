"""Fashion synonyms + light Russian stemming for sparse retrieval.

Expansion is applied to the *query* (and optionally docs). Groups cover
type aliases and morphology that BM25 v1/v2 missed on train/test.
"""

from __future__ import annotations

STOPWORDS = frozenset(
    {
        "на",
        "в",
        "во",
        "с",
        "со",
        "из",
        "для",
        "и",
        "к",
        "ко",
        "по",
        "от",
        "до",
        "не",
        "как",
        "или",
        "а",
        "при",
        "про",
        "над",
        "под",
        "без",
        "каждый",
        "день",
        "стиле",
    }
)

# Each group: any token maps to the whole group (query expansion).
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("лифчик", "лифчика", "бюстгальтер", "бюстгальтера", "бра", "балконет", "пушап"),
    ("лодочки", "лодочек", "туфли", "туфель", "туфля"),
    ("бини", "beanie", "шапка"),
    ("гвоздики", "гвоздик", "пусеты", "пуссеты", "пусет"),
    ("конго", "кольца", "серьгикольца"),
    ("жемчуг", "жемчугом", "жемчуга", "жемчужный", "pearl"),
    ("замша", "замши", "замшевая", "замшевый", "замшевое", "suede"),
    ("экокожа", "экокожи", "экомех", "экомеха"),
    ("плиссе", "плиссированная", "плиссированный", "плиссировка"),
    ("багет", "багета", "baguette"),
    ("хобо", "hobo"),
    ("тоут", "tote", "шоппер", "шопер"),
    ("кроссбоди", "кросс", "боди", "черезплечо"),
    ("скинни", "skinny"),
    ("багги", "baggy", "широкие"),
    ("клеш", "flare", "расклешенные"),
    ("трубы", "straight"),
    ("годе", "godet"),
    ("рыбка", "mermaid", "русалка"),
    ("карандаш", "pencil"),
    ("баллон", "balloon"),
    ("трапеция", "aсилуэт", "трапециевидная"),
    ("комбинация", "комбинации", "slip", "комби"),
    ("казаки", "казак", "cowboy"),
    ("мюли", "mules", "сабо"),
    ("лоферы", "loafers"),
    ("авиатор", "aviator", "пилот"),
    ("панама", "panama"),
    ("косуха", "байкерская", "biker"),
    ("карго", "cargo"),
    ("палаццо", "palazzo"),
    ("чинос", "chino", "чино"),
    ("бананы", "banana"),
    ("халтер", "halter"),
    ("рубчик", "лапша", "рибана"),
    ("бохо", "boho", "бохем"),
    ("нарядный", "нарядное", "нарядная", "вечерний", "вечернее", "вечерняя", "праздничный"),
    ("выпускной", "выпускного", "свадьбу", "свадьба", "свадебное", "свадебный", "вечеринку", "вечеринка"),
    ("винтажная", "винтажный", "винтаж", "ретро"),
    ("модный", "трендовый", "тренд"),
    ("акцентные", "акцент", "крупные", "массивное", "массивные"),
    ("белье", "белья", "бельё", "lingerie"),
    ("клатч", "clutch"),
    ("солнце", "солнцеклеш", "полусолнце"),
    ("открытыми", "открытымиплечами", "открытые", "спущенными"),
    ("кросс",),
)

_SUFFIXES = (
    "ями",
    "ами",
    "ого",
    "ему",
    "ому",
    "ыми",
    "ими",
    "ая",
    "ое",
    "ые",
    "ие",
    "ую",
    "юю",
    "ах",
    "ях",
    "ом",
    "ем",
    "ев",
    "ов",
    "ей",
    "ой",
    "ый",
    "ий",
    "ам",
    "ям",
    "ою",
    "ею",
)


def _build_synonym_index() -> dict[str, frozenset[str]]:
    index: dict[str, frozenset[str]] = {}
    for group in _SYNONYM_GROUPS:
        s = frozenset(group)
        for tok in group:
            index[tok] = s | index.get(tok, frozenset())
    return index


SYNONYMS = _build_synonym_index()

_PHRASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("эко", "кожи"), ("экокожа", "кожа")),
    (("эко", "меха"), ("экомех", "мех", "шуба")),
    (("через", "плечо"), ("кроссбоди", "черезплечо")),
    (("открытыми", "плечами"), ("открытыеплечи", "открытые", "плечи")),
    (("пуш", "ап"), ("пушап", "бюстгальтер", "лифчик")),
    (("сплошной", "подошве"), ("платформа", "танкетка")),
)


def light_stem(token: str) -> str:
    if len(token) < 6:
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def expand_token(token: str) -> list[str]:
    extra = SYNONYMS.get(token, frozenset())
    stemmed = light_stem(token)
    extra = extra | SYNONYMS.get(stemmed, frozenset())
    out = {token, stemmed}
    out.update(extra)
    out.update(light_stem(x) for x in extra)
    return [t for t in out if t and t not in STOPWORDS]


def _apply_phrases(raw: list[str]) -> list[str]:
    if len(raw) < 2:
        return raw
    out: list[str] = []
    i = 0
    while i < len(raw):
        hit = False
        for src, dst in _PHRASES:
            n = len(src)
            if tuple(raw[i : i + n]) == src:
                out.extend(dst)
                i += n
                hit = True
                break
        if not hit:
            out.append(raw[i])
            i += 1
    return out


def query_bm25_tokens(text: str) -> list[str]:
    """Whitespace tokens without stopwords; no stemming (stemming hurt train NDCG)."""
    from catalog_ranking.text import normalize_text

    raw = _apply_phrases(normalize_text(text).split())
    return [t for t in raw if t not in STOPWORDS]


def lexical_tokens(text: str, *, expand: bool) -> list[str]:
    from catalog_ranking.text import normalize_text

    raw = _apply_phrases(normalize_text(text).split())
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if tok in STOPWORDS:
            continue
        pieces = expand_token(tok) if expand else [tok, light_stem(tok)]
        for p in pieces:
            if p in STOPWORDS or p in seen:
                continue
            seen.add(p)
            tokens.append(p)
    return tokens
