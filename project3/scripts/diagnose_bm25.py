"""Diagnose BM25 failures on train queries (no test labels)."""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalog_ranking.config import BM25_B, BM25_K1, DATA_DIR  # noqa: E402
from catalog_ranking.data import load_catalog, load_train, parse_id_list  # noqa: E402
from catalog_ranking.metrics import ndcg_at_k  # noqa: E402
from catalog_ranking.retrieval.bm25 import BM25Retriever  # noqa: E402
from catalog_ranking.text import (  # noqa: E402
    attrs_to_text,
    build_catalog_doc,
    build_query_text,
    normalize_text,
    tokenize,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def field_docs(catalog: pd.DataFrame, fields: tuple[str, ...]) -> list[str]:
    docs = []
    for _, row in catalog.iterrows():
        parts = []
        for f in fields:
            if f == "attrs":
                parts.append(attrs_to_text(row))
            else:
                parts.append(normalize_text(row.get(f, "")))
        docs.append(" ".join(p for p in parts if p))
    return docs


def ranks_of_relevant(retriever: BM25Retriever, query: str, relevant: set[str], pool: int = 500) -> dict[str, int]:
    hits = retriever.search(query, k=min(pool, len(retriever._product_ids)))
    pos = {pid: i + 1 for i, (pid, _) in enumerate(hits)}
    return {rid: pos.get(rid, -1) for rid in relevant}


def mean_safe(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def eval_retriever(name: str, retriever: BM25Retriever, train: pd.DataFrame) -> dict:
    rows = []
    ndcgs = []
    rec10, rec50, rec100 = [], [], []
    for row in train.itertuples(index=False):
        q = build_query_text(row.query)
        rel = set(parse_id_list(row.relevant_ids))
        ranked10 = [pid for pid, _ in retriever.search(q, k=10)]
        ranked100 = [pid for pid, _ in retriever.search(q, k=100)]
        nd = ndcg_at_k(ranked10, rel, k=10)
        if nd is None:
            continue
        ndcgs.append(nd)
        rec10.append(len(rel & set(ranked10)) / len(rel))
        rec50.append(len(rel & set(ranked100[:50])) / len(rel))
        rec100.append(len(rel & set(ranked100)) / len(rel))
        ranks = ranks_of_relevant(retriever, q, rel, pool=2000)
        missing = [rid for rid, r in ranks.items() if r < 0 or r > 10]
        rows.append(
            {
                "id": row.id,
                "query": row.query,
                "n_rel": len(rel),
                "ndcg@10": round(nd, 4),
                "hits@10": len(rel & set(ranked10)),
                "min_rank_rel": min((r for r in ranks.values() if r > 0), default=-1),
                "n_rel_outside_top10": len(missing),
                "q_tokens": tokenize(q),
            }
        )
    table = pd.DataFrame(rows).sort_values("ndcg@10")
    summary = {
        "name": name,
        "ndcg@10": round(mean_safe(ndcgs), 4),
        "recall@10": round(mean_safe(rec10), 4),
        "recall@50": round(mean_safe(rec50), 4),
        "recall@100": round(mean_safe(rec100), 4),
        "n_queries": len(ndcgs),
        "ndcg_zero": int(sum(1 for x in ndcgs if x == 0)),
        "ndcg_lt_0.2": int(sum(1 for x in ndcgs if x < 0.2)),
    }
    return {"summary": summary, "table": table}


def morphology_gaps(train: pd.DataFrame, catalog: pd.DataFrame) -> list[dict]:
    """Queries whose tokens don't appear in relevant product titles (inflection)."""
    id_to_title = dict(zip(catalog["product_id"], catalog["title"]))
    gaps = []
    for row in train.itertuples(index=False):
        q_toks = set(tokenize(row.query))
        rel = parse_id_list(row.relevant_ids)
        titles = " ".join(normalize_text(id_to_title.get(pid, "")) for pid in rel)
        title_toks = set(tokenize(titles))
        missing = sorted(q_toks - title_toks)
        if missing:
            gaps.append({"query": row.query, "tokens_not_in_rel_titles": missing, "n_rel": len(rel)})
    return gaps


def description_stats(catalog: pd.DataFrame) -> dict:
    titles = catalog["title"].map(lambda x: len(tokenize(x)))
    descs = catalog["description"].map(lambda x: len(tokenize(x)))
    docs = [len(tokenize(build_catalog_doc(r))) for _, r in catalog.iterrows()]
    return {
        "title_tokens_median": float(titles.median()),
        "desc_tokens_median": float(descs.median()),
        "full_doc_tokens_median": float(np.median(docs)),
        "desc_empty": int((catalog["description"].map(lambda x: not str(x).strip())).sum()),
        "title_empty": int((catalog["title"].map(lambda x: not str(x).strip())).sum()),
    }


def main() -> int:
    catalog = load_catalog(DATA_DIR)
    train = load_train(DATA_DIR)
    pids = catalog["product_id"].tolist()

    variants = {
        "title": ("title",),
        "title+subject": ("title", "subject"),
        "title+desc": ("title", "description"),
        "full": ("title", "description", "subject", "category", "attrs"),
        "title_x3+rest": None,
    }

    reports = []
    tables = {}
    for name, fields in variants.items():
        retriever = BM25Retriever(k1=BM25_K1, b=BM25_B)
        if name == "title_x3+rest":
            docs = []
            for _, row in catalog.iterrows():
                t = normalize_text(row.get("title", ""))
                rest = " ".join(
                    [
                        normalize_text(row.get("description", "")),
                        normalize_text(row.get("subject", "")),
                        normalize_text(row.get("category", "")),
                        attrs_to_text(row),
                    ]
                )
                docs.append(" ".join([t, t, t, rest]).strip())
        else:
            docs = field_docs(catalog, fields)
        retriever.fit(docs, pids)
        pack = eval_retriever(name, retriever, train)
        reports.append(pack["summary"])
        tables[name] = pack["table"]
        logger.info("%s %s", name, pack["summary"])

    full_table = tables["full"]
    out_dir = ROOT / "submissions" / "bm25"
    full_table.to_csv(out_dir / "train_query_ndcg.csv", index=False)
    gaps = morphology_gaps(train, catalog)
    stats = description_stats(catalog)

    worst = full_table.head(15).to_dict(orient="records")
    best = full_table.tail(8).to_dict(orient="records")

    payload = {
        "public_lb": 0.39746,
        "train_full_doc_ndcg": reports[-2] if False else None,
        "field_ablation": reports,
        "catalog_text_stats": stats,
        "queries_with_tokens_absent_from_rel_titles": gaps[:40],
        "n_queries_morph_gap": len(gaps),
        "worst_queries": worst,
        "best_queries": best,
        "interpretation": {
            "lb_vs_train": "public 0.39746 vs train-all 0.41 — same ballpark; not a broken CSV, a weak retriever",
            "rank": "last among ~26; top-5 ~0.66 — gap is semantic/morphology + field mix, not format",
        },
    }
    # fix train_full
    payload["train_full_doc_ndcg"] = next(r for r in reports if r["name"] == "full")

    (out_dir / "diagnosis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote diagnosis to %s", out_dir / "diagnosis.json")
    print(json.dumps({"ablation": reports, "n_morph_gap": len(gaps), "stats": stats}, ensure_ascii=False, indent=2))
    print("\nWORST 12")
    print(full_table.head(12)[["query", "n_rel", "ndcg@10", "hits@10", "min_rank_rel"]].to_string(index=False))
    print("\nBEST 8")
    print(full_table.tail(8)[["query", "n_rel", "ndcg@10", "hits@10"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
