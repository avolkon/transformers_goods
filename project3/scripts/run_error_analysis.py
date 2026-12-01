"""Step 4: lowest NDCG queries for the current best sparse BM25F."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import ARTIFACTS_DIR, DATA_DIR, TOP_K_SUBMIT  # noqa: E402
from catalog_ranking.data import load_catalog, load_train, parse_id_list  # noqa: E402
from catalog_ranking.metrics import ndcg_at_k, per_query_metrics  # noqa: E402
from catalog_ranking.preprocess import field_document, lexical_tokens  # noqa: E402
from catalog_ranking.retrieval.bm25f import BM25FRetriever  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
OUT = ARTIFACTS_DIR / "error_analysis"


def classify(query: str, rel_titles: list[str], hits: int, ndcg: float) -> str:
    q = query.lower()
    joined = " ".join(rel_titles).lower()
    if "рыжий" in q and "розов" in joined:
        return "label_noise"
    intent = any(w in q for w in ("выпускной", "свадьб", "отпуск", "каждый день", "нарядн"))
    if intent and hits == 0:
        return "intent_not_in_card_text"
    if hits == 0:
        return "no_lexical_overlap"
    if ndcg < 0.3:
        return "weak_ranking_among_matches"
    return "other"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ARTIFACTS_DIR / "best_sparse.json").read_text(encoding="utf-8"))
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    pids = catalog["product_id"].tolist()
    catalog_ix = catalog.set_index("product_id", drop=False)
    corpora = {
        field: [lexical_tokens(field_document(row, field)) for _, row in catalog.iterrows()]
        for field in ("title", "subject", "description", "attrs")
    }
    retr = BM25FRetriever(weights=spec["weights"], k1=spec["k1"], b=spec["b"])
    retr.fit_tokenized(corpora, pids)

    rows = []
    for rec in train.itertuples(index=False):
        rel = set(parse_id_list(rec.relevant_ids))
        ranked = [pid for pid, _ in retr.search(rec.query, k=TOP_K_SUBMIT)]
        m = per_query_metrics(ranked, rel)
        titles = [str(catalog_ix.loc[pid]["title"]) for pid in parse_id_list(rec.relevant_ids)]
        pred_titles = [str(catalog_ix.loc[pid]["title"]) for pid in ranked]
        reason = classify(rec.query, titles, int(round((m["recall"] or 0) * len(rel))), m["ndcg"] or 0.0)
        rows.append(
            {
                "id": rec.id,
                "query": rec.query,
                "ndcg@10": m["ndcg"],
                "mrr@10": m["mrr"],
                "recall@10": m["recall"],
                "map@10": m["map"],
                "n_rel": len(rel),
                "hits@10": len(rel & set(ranked)),
                "reason": reason,
                "relevant_titles": " | ".join(titles[:5]),
                "pred_top10": " | ".join(pred_titles),
            }
        )
    frame = pd.DataFrame(rows).sort_values("ndcg@10")
    frame.to_csv(OUT / "per_query_metrics.csv", index=False)
    worst = frame.head(15)
    worst.to_csv(OUT / "worst15.csv", index=False)
    reason_counts = frame["reason"].value_counts()
    reason_counts.to_csv(OUT / "reason_counts.csv")

    lines = [
        "# Error analysis (best sparse BM25F, train queries)",
        "",
        f"Model: lemmas+stopwords, weights {spec['weights']}, k1={spec['k1']}, b={spec['b']}.",
        f"CV NDCG@10 {spec['cv']['ndcg@10_mean']:.3f} ± {spec['cv']['ndcg@10_std']:.3f}.",
        "",
        "## Reason counts (all 58 queries)",
        reason_counts.to_markdown(),
        "",
        "## 15 lowest NDCG@10",
        worst[["query", "ndcg@10", "hits@10", "n_rel", "reason"]].to_markdown(index=False),
        "",
        "## Directions",
        "- intent_not_in_card_text: need dense/hybrid or query expansion (wedding/prom → evening dress), not more BM25 k1.",
        "- no_lexical_overlap: synonyms (baguette, loafers) or e5/bge.",
        "- label_noise: do not fit LTR to those queries too hard.",
        "- weak_ranking_among_matches: LTR/reranker on top-200.",
        "",
        "Cross-encoder bge-reranker-v2-m3: ~58×200 pairs on CPU estimated 5–15 min per full pass; GPU would be ~1 min. Not run until An agrees (assignment step 3.5).",
    ]
    try:
        (OUT / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        body = frame.head(15)[["query", "ndcg@10", "hits@10", "n_rel", "reason"]].to_string(index=False)
        (OUT / "error_analysis.md").write_text(
            "# Error analysis\n\n" + reason_counts.to_string() + "\n\n" + body,
            encoding="utf-8",
        )
    logging.info("wrote %s", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
