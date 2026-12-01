# Error analysis (best sparse BM25F, train queries)

Model: lemmas+stopwords, weights {'title': 2.0, 'subject': 2.0, 'description': 0.5, 'attrs': 1.0}, k1=1.5, b=0.5.
CV NDCG@10 0.593 ± 0.108.

## Reason counts (all 58 queries)
| reason                     |   count |
|:---------------------------|--------:|
| other                      |      49 |
| weak_ranking_among_matches |       5 |
| no_lexical_overlap         |       3 |
| label_noise                |       1 |

## 15 lowest NDCG@10
| query                     |   ndcg@10 |   hits@10 |   n_rel | reason                     |
|:--------------------------|----------:|----------:|--------:|:---------------------------|
| замшевая куртка           |  0        |         0 |       3 | no_lexical_overlap         |
| рыжий ремень              |  0        |         0 |       1 | label_noise                |
| лифчик кружевной          |  0        |         0 |       8 | no_lexical_overlap         |
| топ бохо                  |  0        |         0 |       7 | no_lexical_overlap         |
| винтажная брошь           |  0.082746 |         1 |       7 | weak_ranking_among_matches |
| платье на выпускной       |  0.106337 |         1 |       7 | weak_ranking_among_matches |
| костюм в отпуск           |  0.137438 |         1 |       7 | weak_ranking_among_matches |
| нарядный комбинезон       |  0.15102  |         1 |       4 | weak_ranking_among_matches |
| жакет из эко-кожи         |  0.289065 |         1 |       1 | weak_ranking_among_matches |
| черный классический жакет |  0.330489 |         3 |       7 | other                      |
| акцентные серьги          |  0.330874 |         4 |      10 | other                      |
| сумка багет               |  0.358954 |         2 |      10 | other                      |
| широкий ремень            |  0.378524 |         3 |       7 | other                      |
| золотой браслет           |  0.386853 |         1 |       1 | other                      |
| платье на свадьбу подруги |  0.39038  |         1 |       4 | other                      |

## Directions
- intent_not_in_card_text: need dense/hybrid or query expansion (wedding/prom → evening dress), not more BM25 k1.
- no_lexical_overlap: synonyms (baguette, loafers) or e5/bge.
- label_noise: do not fit LTR to those queries too hard.
- weak_ranking_among_matches: LTR/reranker on top-200.

Cross-encoder bge-reranker-v2-m3: ~58×200 pairs on CPU estimated 5–15 min per full pass; GPU would be ~1 min. Not run until An agrees (assignment step 3.5).