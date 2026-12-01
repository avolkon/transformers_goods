"""Step 1 EDA: distributions, missingness, overlap, conclusions for ranking."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import ARTIFACTS_DIR, DATA_DIR, RANDOM_SEED  # noqa: E402
from catalog_ranking.data import load_catalog, load_test, load_train, parse_id_list  # noqa: E402
from catalog_ranking.lemma import lemmatize_tokens  # noqa: E402
from catalog_ranking.overlap import field_texts, overlap_share, token_set  # noqa: E402
from catalog_ranking.text import parse_attr_json, tokenize  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUT = ARTIFACTS_DIR / "eda"
RNG = np.random.default_rng(RANDOM_SEED)
N_NEG = 20


def savefig(name: str) -> Path:
    path = OUT / name
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def hist_series(values: np.ndarray, title: str, xlabel: str, filename: str) -> dict:
    plt.figure(figsize=(7, 4))
    plt.hist(values, bins=min(40, max(8, int(np.sqrt(len(values)) or 1))), color="#3b6ea5", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    savefig(filename)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)) if len(values) else 0.0,
        "plot": filename,
    }


def json_error_rate(series: pd.Series) -> dict[str, float]:
    empty = 0
    ok = 0
    bad = 0
    for raw in series:
        s = str(raw).strip()
        if not s or s.lower() in {"nan", "none", "null", "[]"}:
            empty += 1
            continue
        try:
            data = json.loads(s)
            if isinstance(data, list):
                ok += 1
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    n = len(series)
    return {"empty_or_list_empty": empty / n, "ok_list": ok / n, "broken": bad / n, "n": n}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    test = load_test(DATA_DIR)
    catalog_ix = catalog.set_index("product_id", drop=False)

    q_train_len = np.array([len(tokenize(q)) for q in train["query"]], dtype=float)
    q_test_len = np.array([len(tokenize(q)) for q in test["query"]], dtype=float)
    query_stats = {
        "train": hist_series(q_train_len, "Train query length (tokens)", "tokens", "query_len_train.png"),
        "test": hist_series(q_test_len, "Test query length (tokens)", "tokens", "query_len_test.png"),
    }

    title_len = np.array([len(tokenize(t)) for t in catalog["title"]], dtype=float)
    desc_len = np.array([len(tokenize(t)) for t in catalog["description"]], dtype=float)
    attr_len = np.array(
        [
            len(parse_attr_json(r.color)) + len(parse_attr_json(r.length)) + len(parse_attr_json(r.material))
            for r in catalog.itertuples(index=False)
        ],
        dtype=float,
    )
    length_stats = {
        "title": hist_series(title_len, "Title length (tokens)", "tokens", "title_len.png"),
        "description": hist_series(desc_len, "Description length (tokens)", "tokens", "desc_len.png"),
        "attrs": hist_series(attr_len, "Attribute value count", "values", "attr_count.png"),
    }

    missing = {}
    for col in catalog.columns:
        empty = catalog[col].map(lambda x: str(x).strip() == "").mean()
        missing[col] = round(float(empty), 4)
    pd.Series(missing, name="empty_rate").to_csv(OUT / "missing_rates.csv")
    plt.figure(figsize=(8, 4))
    keys = list(missing)
    plt.bar(keys, [missing[k] for k in keys], color="#c47c3b")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("empty rate")
    plt.title("Catalog empty fields")
    savefig("missing_fields.png")

    prices = pd.to_numeric(catalog["price"], errors="coerce")
    price_na = float(prices.isna().mean())
    valid = prices.dropna()
    q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    n_hi = int((valid > hi).sum())
    price_stats = {
        "na_rate": price_na,
        "median": float(valid.median()),
        "p95": float(valid.quantile(0.95)),
        "iqr_high": float(hi),
        "n_iqr_outliers": n_hi,
        "decision": "price not used in stage-1 ranker; clip/log only if LTR includes it",
    }
    hist_series(valid.to_numpy(dtype=float), "Price (raw)", "price", "price_hist.png")

    json_stats = {col: json_error_rate(catalog[col]) for col in ("color", "length", "material")}
    pd.DataFrame(json_stats).T.to_csv(OUT / "json_attr_quality.csv")

    n_rel = np.array([len(parse_id_list(x)) for x in train["relevant_ids"]], dtype=float)
    rel_stats = hist_series(n_rel, "Relevant products per train query", "count", "rel_per_query.png")
    rel_stats["share_lt_10"] = float((n_rel < 10).mean())
    rel_stats["share_eq_10"] = float((n_rel == 10).mean())

    rel_subjects: list[str] = []
    rel_categories: list[str] = []
    for raw in train["relevant_ids"]:
        for pid in parse_id_list(raw):
            row = catalog_ix.loc[pid]
            rel_subjects.append(str(row["subject"]))
            rel_categories.append(str(row["category"]))
    subj_counts = pd.Series(rel_subjects).value_counts(normalize=True).head(15)
    cat_counts = pd.Series(rel_categories).value_counts(normalize=True).head(15)
    subj_counts.to_csv(OUT / "relevant_subject_share.csv")
    cat_counts.to_csv(OUT / "relevant_category_share.csv")
    plt.figure(figsize=(8, 5))
    subj_counts.sort_values().plot(kind="barh", color="#3b6ea5")
    plt.title("Subject share among relevant cards")
    plt.xlabel("share")
    savefig("relevant_subjects.png")

    overlap_rows = []
    all_ids = catalog["product_id"].tolist()
    for rec in train.itertuples(index=False):
        q_raw = token_set(rec.query, lemmas=False)
        q_lem = token_set(rec.query, lemmas=True)
        rel_ids = parse_id_list(rec.relevant_ids)
        neg_pool = [pid for pid in RNG.choice(all_ids, size=N_NEG + len(rel_ids), replace=False) if pid not in set(rel_ids)]
        negs = neg_pool[:N_NEG]
        for pid, is_rel in [(p, 1) for p in rel_ids] + [(p, 0) for p in negs]:
            row = catalog_ix.loc[pid]
            fields = field_texts(row)
            item = {"query": rec.query, "is_relevant": is_rel, "product_id": pid}
            for lemmas, tag in ((False, "raw"), (True, "lemma")):
                qset = q_lem if lemmas else q_raw
                for fname, ftext in fields.items():
                    item[f"ov_{tag}_{fname}"] = overlap_share(qset, token_set(ftext, lemmas=lemmas))
            overlap_rows.append(item)
    ov = pd.DataFrame(overlap_rows)
    ov.to_csv(OUT / "token_overlap_pairs.csv", index=False)

    corr_cols = [c for c in ov.columns if c.startswith("ov_")]
    means = ov.groupby("is_relevant")[corr_cols].mean()
    means.to_csv(OUT / "overlap_means_rel_vs_neg.csv")
    corr = ov[corr_cols + ["is_relevant"]].corr(numeric_only=True)["is_relevant"].drop("is_relevant")
    corr.sort_values(ascending=False).to_csv(OUT / "overlap_corr_with_relevance.csv")

    plt.figure(figsize=(8, 5))
    corr.sort_values().plot(kind="barh", color="#5a8f5a")
    plt.title("Correlation of token-overlap features with relevance")
    plt.xlabel("Pearson r")
    savefig("overlap_corr.png")

    lemma_gain = {}
    for field in ("title", "description", "attrs", "subject"):
        raw_c = float(corr.get(f"ov_raw_{field}", 0.0))
        lem_c = float(corr.get(f"ov_lemma_{field}", 0.0))
        lemma_gain[field] = {"corr_raw": raw_c, "corr_lemma": lem_c, "delta": lem_c - raw_c}

    q_tokens_all = []
    for q in list(train["query"]) + list(test["query"]):
        q_tokens_all.extend(tokenize(q))
    freq = pd.Series(q_tokens_all).value_counts().head(30)
    freq.to_csv(OUT / "query_token_freq.csv")
    plt.figure(figsize=(8, 6))
    freq.sort_values().plot(kind="barh", color="#888")
    plt.title("Frequent query tokens (train+test)")
    savefig("query_token_freq.png")

    stop_candidates = [w for w, n in freq.items() if w in {"на", "в", "с", "из", "для", "и", "по"}]

    title_better = float(means.loc[1, "ov_raw_title"] - means.loc[1, "ov_raw_description"])
    lemma_title_delta = lemma_gain["title"]["delta"]

    conclusions = f"""# EDA conclusions (step 1)

Numbers from `artifacts/eda/`. Used for preprocessing, BM25F weights, and LTR features.

1. **Scale.** Catalog {len(catalog)} cards, train {len(train)} queries, test {len(test)} queries. Few labels → query-level CV only, no split by product. (row counts)

2. **Queries are short.** Train median {query_stats['train']['median']:.1f} tokens (p95 {query_stats['train']['p95']:.1f}), test median {query_stats['test']['median']:.1f}. Sparse match is brittle; field weights and lemmas matter more than long n-grams. Plot: `query_len_train.png`.

3. **Title is the only dense lexical field.** Title median {length_stats['title']['median']:.1f} tokens; description median {length_stats['description']['median']:.1f} but empty rate {missing['description']:.2%}. Decision: BM25F weight(title) >> weight(description); do not concatenate fields with equal weight (v1 failure). Plots: `title_len.png`, `desc_len.png`, `missing_fields.png`.

4. **Relevance list length.** Mean {rel_stats['mean']:.2f}, share with <10 gold {rel_stats['share_lt_10']:.2%}. IDCG uses min(10, |rel|); queries with 1 gold are high-variance. Plot: `rel_per_query.png`.

5. **Token overlap vs relevance.** Mean raw title overlap on relevant vs negatives: {float(means.loc[1, 'ov_raw_title']):.3f} vs {float(means.loc[0, 'ov_raw_title']):.3f}. Description overlap is weaker ({float(means.loc[1, 'ov_raw_description']):.3f} vs {float(means.loc[0, 'ov_raw_description']):.3f}). Pearson r with is_relevant: title {float(corr.get('ov_raw_title', 0)):.3f}, subject {float(corr.get('ov_raw_subject', 0)):.3f}, attrs {float(corr.get('ov_raw_attrs', 0)):.3f}. Decision: LTR features = overlap_title, overlap_subject, overlap_attrs, exact color/material hits. Table: `overlap_corr_with_relevance.csv`, plot `overlap_corr.png`.

6. **Lemmatization.** Title overlap correlation raw vs lemma: {lemma_gain['title']['corr_raw']:.3f} vs {lemma_gain['title']['corr_lemma']:.3f} (delta {lemma_title_delta:.3f}). Decision: {'use lemmas in sparse index' if lemma_title_delta >= 0.01 else 'keep lemmas as an optional CV axis, do not force them if delta is tiny'}.

7. **Stopwords.** Frequent function words: {', '.join(stop_candidates) or 'none dominant'}. Decision: drop them in BM25 queries (they matched 'на выпускной' noise). Plot: `query_token_freq.png`.

8. **JSON attributes.** Broken JSON rates: { {k: v['broken'] for k, v in json_stats.items()} }. Empty lists are common. Decision: parse with fallback to empty; missing attr ≠ negative evidence in LTR (missingness flag instead). Table: `json_attr_quality.csv`.

9. **Price.** NA rate {price_na:.2%}, IQR outliers {n_hi}. Decision: stage-1 ranker ignores price; optional log-price LTR feature later. Plot: `price_hist.png`.

10. **v1/v2 implication.** Equal-weight concat of description diluted title (title overlap advantage {title_better:.3f}). BM25F / title boost is the sparse baseline to beat, not flat BM25.
"""
    (OUT / "eda_conclusions.md").write_text(conclusions, encoding="utf-8")
    summary = {
        "n_catalog": len(catalog),
        "missing": missing,
        "query_stats": query_stats,
        "length_stats": length_stats,
        "rel_stats": rel_stats,
        "price_stats": price_stats,
        "json_stats": json_stats,
        "lemma_gain": lemma_gain,
        "stop_candidates": stop_candidates,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("EDA written to %s", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
