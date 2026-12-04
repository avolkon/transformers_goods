"""avo-ir2 (1).ipynb → notebooks/avo_IR3.ipynb: детерминированный top-k и attrs без _asdict."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "avo-ir2 (1).ipynb"
OUT = ROOT / "notebooks" / "avo_IR3.ipynb"


def join_src(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def set_src(cell: dict, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    cell["source"] = [ln + "\n" for ln in text.split("\n")[:-1]]
    cell["outputs"] = []
    cell["execution_count"] = None


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    n_asdict = 0
    n_argp = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        text = join_src(cell)
        title = text.splitlines()[0] if text.strip() else ""

        if title.startswith("# @title Проверки контракта"):
            text = text.replace(
                "PRODUCT_IDS = catalog[\"product_id\"].tolist()\n",
                "PRODUCT_IDS = catalog[\"product_id\"].tolist()\n"
                "# Строковый ключ для ничьих BM25: одинаков на Windows и Kaggle.\n"
                "PRODUCT_ID_KEYS = np.asarray(PRODUCT_IDS)\n",
            )

        if title.startswith("# @title Нормализация"):
            old = '''def attrs_text(row: pd.Series) -> str:
    """Склейка нормализованных color, length, material."""
    parts: list[str] = []
    for col in ("color", "length", "material"):
        parts.extend(parse_attr_json(row.get(col, "")))
    return " ".join(parts)
'''
            new = '''def attrs_from_cells(color, length, material) -> str:
    """Склейка JSON-атрибутов без Series и без _asdict()."""
    parts: list[str] = []
    for cell in (color, length, material):
        parts.extend(parse_attr_json(cell))
    return " ".join(parts)


def attrs_text(row: pd.Series) -> str:
    """То же для строки DataFrame (CATALOG_IX.loc)."""
    return attrs_from_cells(
        row.get("color", ""),
        row.get("length", ""),
        row.get("material", ""),
    )
'''
            if old not in text:
                raise SystemExit("attrs_text block not found")
            text = text.replace(old, new)

        if title.startswith("# @title Плоский BM25 для жёстких негативов"):
            text = text.replace(
                "            attrs_text(pd.Series(rec._asdict())),",
                "            attrs_from_cells(rec.color, rec.length, rec.material),",
            )
            old_hn = '''def hard_negatives(query: str, rel: set[str], k: int) -> list[str]:
    """k карточек с наибольшим плоским BM25 вне gold."""
    scores = np.asarray(bm25_hard.get_scores(tokenize(query)), dtype=float)
    take = min(k * 3, len(scores) - 1)
    idx = np.argpartition(-scores, kth=take)[:take]
    idx = idx[np.argsort(-scores[idx])]
    out: list[str] = []
    for i in idx:
        pid = PRODUCT_IDS[i]
        if pid not in rel:
            out.append(pid)
        if len(out) >= k:
            break
    return out
'''
            new_hn = '''def hard_negatives(query: str, rel: set[str], k: int) -> list[str]:
    """k карточек с наибольшим плоским BM25 вне gold."""
    scores = np.asarray(bm25_hard.get_scores(tokenize(query)), dtype=float)
    order = np.lexsort((PRODUCT_ID_KEYS, -scores))
    out: list[str] = []
    for i in order:
        pid = PRODUCT_IDS[i]
        if pid not in rel:
            out.append(pid)
        if len(out) >= k:
            break
    return out
'''
            if old_hn not in text:
                raise SystemExit("hard_negatives not found")
            text = text.replace(old_hn, new_hn)

        if title.startswith("# @title Поиск BM25 и проверка submission"):
            old_ok = '''def search_okapi(model, query_tokens, k=TOP_K):
    """Top-k id по одному BM25Okapi."""
    if query_tokens:
        scores = np.asarray(model.get_scores(query_tokens), dtype=float)
    else:
        scores = np.zeros(len(PRODUCT_IDS))
    k = min(k, len(PRODUCT_IDS))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [PRODUCT_IDS[i] for i in idx]
'''
            new_ok = '''def top_ids_by_score(scores, k=TOP_K):
    """Убывающий score; при равенстве — product_id по возрастанию."""
    scores = np.asarray(scores, dtype=np.float64)
    k = min(k, len(PRODUCT_IDS))
    order = np.lexsort((PRODUCT_ID_KEYS, -scores))
    return [PRODUCT_IDS[i] for i in order[:k]]


def search_okapi(model, query_tokens, k=TOP_K):
    """Top-k id по одному BM25Okapi."""
    if query_tokens:
        scores = np.asarray(model.get_scores(query_tokens), dtype=float)
    else:
        scores = np.zeros(len(PRODUCT_IDS), dtype=np.float64)
    return top_ids_by_score(scores, k=k)
'''
            if old_ok not in text:
                raise SystemExit("search_okapi not found")
            text = text.replace(old_ok, new_ok)
            old_w = (
                "            scores += float(weights.get(field, 0.0)) * part\n"
                "    k = min(k, len(PRODUCT_IDS))\n"
                "    idx = np.argpartition(-scores, kth=k - 1)[:k]\n"
                "    idx = idx[np.argsort(-scores[idx])]\n"
                "    return [PRODUCT_IDS[i] for i in idx]\n"
            )
            new_w = (
                "            scores += float(weights.get(field, 0.0)) * part\n"
                "    return top_ids_by_score(scores, k=k)\n"
            )
            if old_w not in text:
                raise SystemExit("search_weighted tail not found")
            text = text.replace(old_w, new_w)

        if title.startswith("# @title Baseline BM25"):
            text = text.replace(
                "            attrs_text(pd.Series(rec._asdict())),",
                "            attrs_from_cells(rec.color, rec.length, rec.material),",
            )

        if title.startswith("# @title Корпуса полей и индекс финала"):
            old_fr = '''FIELD_RAW = {f: [] for f in FIELDS}
for rec in catalog.itertuples(index=False):
    series = pd.Series(rec._asdict())
    FIELD_RAW["title"].append(str(rec.title or ""))
    FIELD_RAW["subject"].append(str(rec.subject or ""))
    FIELD_RAW["description"].append(str(rec.description or ""))
    FIELD_RAW["attrs"].append(attrs_text(series))
'''
            new_fr = '''FIELD_RAW = {
    "title": catalog["title"].astype(str).tolist(),
    "subject": catalog["subject"].astype(str).tolist(),
    "description": catalog["description"].astype(str).tolist(),
    "attrs": [
        attrs_from_cells(c, ln, m)
        for c, ln, m in zip(
            catalog["color"], catalog["length"], catalog["material"]
        )
    ],
}
'''
            if old_fr not in text:
                raise SystemExit("FIELD_RAW not found")
            text = text.replace(old_fr, new_fr)

        if title.startswith("# @title Кэш скоров полей"):
            old_r = '''    k = min(k, len(PRODUCT_IDS))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [PRODUCT_IDS[i] for i in idx]
'''
            new_r = '''    return top_ids_by_score(scores, k=k)
'''
            if old_r not in text:
                raise SystemExit("rank_from_parts tail not found")
            text = text.replace(old_r, new_r)

        n_asdict += text.count("._asdict(")
        n_argp += text.count("argpartition")
        if "._asdict(" in text or "argpartition" in text:
            print("LEFT", title, "asdict", text.count("._asdict("), "argp", text.count("argpartition"))
        set_src(cell, text)

    if n_asdict:
        raise SystemExit("_asdict still present: %s" % n_asdict)
    if n_argp:
        raise SystemExit("argpartition still present: %s" % n_argp)

    for cell in nb["cells"]:
        if cell.get("cell_type") == "markdown":
            continue
        cell["outputs"] = []
        cell["execution_count"] = None

    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
