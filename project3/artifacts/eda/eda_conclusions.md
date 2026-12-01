# EDA conclusions (step 1)

Numbers from `artifacts/eda/`. Used for preprocessing, BM25F weights, and LTR features.

1. **Scale.** Catalog 35247 cards, train 58 queries, test 137 queries. Few labels → query-level CV only, no split by product. (row counts)

2. **Queries are short.** Train median 2.0 tokens (p95 4.0), test median 2.0. Sparse match is brittle; field weights and lemmas matter more than long n-grams. Plot: `query_len_train.png`.

3. **Title is the only dense lexical field.** Title median 3.0 tokens; description median 8.0 but empty rate 41.81%. Decision: BM25F weight(title) >> weight(description); do not concatenate fields with equal weight (v1 failure). Plots: `title_len.png`, `desc_len.png`, `missing_fields.png`.

4. **Relevance list length.** Mean 7.00, share with <10 gold 63.79%. IDCG uses min(10, |rel|); queries with 1 gold are high-variance. Plot: `rel_per_query.png`.

5. **Token overlap vs relevance.** Mean raw title overlap on relevant vs negatives: 0.656 vs 0.011. Description overlap is weaker (0.619 vs 0.036). Pearson r with is_relevant: title 0.859, subject 0.443, attrs 0.252. Decision: LTR features = overlap_title, overlap_subject, overlap_attrs, exact color/material hits. Table: `overlap_corr_with_relevance.csv`, plot `overlap_corr.png`.

6. **Lemmatization.** Title overlap correlation raw vs lemma: 0.859 vs 0.881 (delta 0.022). Decision: use lemmas in sparse index.

7. **Stopwords.** Frequent function words: с, на, в. Decision: drop them in BM25 queries (they matched 'на выпускной' noise). Plot: `query_token_freq.png`.

8. **JSON attributes.** Broken JSON rates: {'color': 0.0, 'length': 0.0, 'material': 0.0}. Empty lists are common. Decision: parse with fallback to empty; missing attr ≠ negative evidence in LTR (missingness flag instead). Table: `json_attr_quality.csv`.

9. **Price.** NA rate 0.00%, IQR outliers 2643. Decision: stage-1 ranker ignores price; optional log-price LTR feature later. Plot: `price_hist.png`.

10. **v1/v2 implication.** Equal-weight concat of description diluted title (title overlap advantage 0.036). BM25F / title boost is the sparse baseline to beat, not flat BM25.
