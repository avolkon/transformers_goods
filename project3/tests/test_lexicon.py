from catalog_ranking.lexicon import expand_token, lexical_tokens, light_stem
from catalog_ranking.retrieval.fusion import rrf_fuse


def test_stem_zhemchug():
    assert light_stem("жемчугом") == "жемчуг"


def test_expand_lifchik():
    got = set(expand_token("лифчик"))
    assert "бюстгальтер" in got


def test_query_expand_lodochki():
    toks = lexical_tokens("лодочки", expand=True)
    assert "туфли" in toks


def test_stopwords_dropped():
    toks = lexical_tokens("платье на выпускной", expand=True)
    assert "на" not in toks
    assert "выпускной" in toks or "свадьба" in toks


def test_rrf_prefers_consensus():
    a = ["1", "2", "3"]
    b = ["2", "1", "4"]
    fused = rrf_fuse(a, b, top_n=2)
    assert fused[0] in {"1", "2"}
