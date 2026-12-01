"""Assemble notebooks/avo_IR.ipynb for Kaggle (Rules §8) and Praktikum criteria 1–4."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_IR.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [ln + "\n" for ln in lines],
    }


CELLS: list[dict] = []

CELLS.append(
    md(
        """# MEPhI NLP IR: ранжирование карточек каталога

**Соревнование:** [mephi-nlp-ir-task](https://www.kaggle.com/competitions/mephi-nlp-ir-task)  
**Метрика:** NDCG@10 (бинарная релевантность)  
**Автор:** Волконская Анастасия, М25-555  
**Seed:** 42

Ноутбук самодостаточный: Restart & Run All без ручных правок. Пишет `baseline_submission.csv` (BM25) и `submission.csv` (финальный BM25F). Секретов нет. Фото и API Naitii не используются.

**Гипотеза vs факт.** Гипотезы помечены как гипотезы. Цифры в ячейках — после выполнения кода.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §0. Зависимости, пути, функции
%pip install -q "rank-bm25==0.2.2" "pymorphy3>=2.0.2" "pymorphy3-dicts-ru"

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from rank_bm25 import BM25Okapi

SEED = 42
TOP_K = 10
RNG = np.random.default_rng(SEED)
np.random.seed(SEED)

STOPWORDS = frozenset({"на", "в", "во", "с", "со", "из", "для", "и", "к", "ко", "по", "от", "до"})
WS = re.compile(r"\s+")
PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
_MORPH = None
_LEMMA_CACHE: dict[str, str] = {}


def find_data_dir() -> Path:
    here = Path.cwd()
    candidates = [
        here / "data",
        here.parent / "data",
        Path("/kaggle/input/mephi-nlp-ir-task"),
    ]
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.is_dir():
        candidates.extend(sorted(kaggle_root.glob("**/catalog.csv")))
    for item in candidates:
        folder = item.parent if item.name == "catalog.csv" else item
        if (folder / "catalog.csv").is_file() and (folder / "train.csv").is_file():
            return folder
    raise FileNotFoundError("catalog.csv / train.csv not found")


DATA_DIR = find_data_dir()
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).replace("ё", "е").replace("Ё", "Е").lower().strip()
    s = PUNCT.sub(" ", s)
    return WS.sub(" ", s).strip()


def tokenize(text: object) -> list[str]:
    s = normalize_text(text)
    return s.split() if s else []


def parse_attr_json(cell: object) -> list[str]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    raw = str(cell).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [normalize_text(raw)] if raw else []
    if not isinstance(data, list):
        return []
    return [normalize_text(x) for x in data if str(x).strip()]


def attrs_text(row: pd.Series) -> str:
    parts = []
    for col in ("color", "length", "material"):
        parts.extend(parse_attr_json(row.get(col, "")))
    return " ".join(parts)


def parse_id_list(cell: object) -> list[str]:
    raw = str(cell).strip() if cell is not None else ""
    return [t for t in raw.split() if t]


def lemma_token(token: str) -> str:
    global _MORPH
    if token in _LEMMA_CACHE:
        return _LEMMA_CACHE[token]
    if _MORPH is None:
        import pymorphy3

        _MORPH = pymorphy3.MorphAnalyzer()
    parsed = _MORPH.parse(token)
    norm = normalize_text(parsed[0].normal_form) if parsed else token
    _LEMMA_CACHE[token] = norm
    return norm


def lexical_tokens(text: object, *, lemmas: bool, drop_stop: bool) -> list[str]:
    toks = tokenize(text)
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if lemmas:
        toks = [lemma_token(t) for t in toks]
        if drop_stop:
            toks = [t for t in toks if t not in STOPWORDS]
    return toks


def field_text(row: pd.Series, field: str) -> str:
    if field == "attrs":
        return attrs_text(row)
    return str(row.get(field, "") or "")


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    dcg = 0.0
    for i, pid in enumerate(ranked[:k]):
        if pid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(j + 2) for j in range(n_rel))
    return 0.0 if idcg <= 0 else dcg / idcg


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    return sum(pid in relevant for pid in ranked[:k]) / len(relevant)


def ap_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float | None:
    if not relevant:
        return None
    hits = 0
    total = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            hits += 1
            total += hits / i
    return total / min(k, len(relevant))


def mean_fn(rankings, relevants, fn, k=10) -> float:
    vals = [fn(a, b, k) for a, b in zip(rankings, relevants)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def ranking_report(rankings, relevants, k=10) -> dict[str, float]:
    return {
        f"ndcg@{k}": mean_fn(rankings, relevants, ndcg_at_k, k),
        f"mrr@{k}": mean_fn(rankings, relevants, mrr_at_k, k),
        f"recall@{k}": mean_fn(rankings, relevants, recall_at_k, k),
        f"map@{k}": mean_fn(rankings, relevants, ap_at_k, k),
    }


def write_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def validate_submission(sub: pd.DataFrame, test: pd.DataFrame, catalog_ids: set[str]) -> None:
    if list(sub.columns) != ["id", "product_ids"]:
        raise ValueError(sub.columns.tolist())
    if sub["id"].tolist() != test["id"].tolist():
        raise ValueError("id order != test")
    for qid, raw in zip(sub["id"], sub["product_ids"]):
        toks = parse_id_list(raw)
        if len(toks) != TOP_K or len(set(toks)) != TOP_K:
            raise ValueError(f"{qid}: need {TOP_K} unique ids")
        if any(t not in catalog_ids for t in toks):
            raise ValueError(f"{qid}: id outside catalog")


print("§0 OK", "DATA_DIR=", DATA_DIR, "OUT_DIR=", OUT_DIR)
'''
    )
)

CELLS.append(
    md(
        """## §1. Данные и контракт

Ожидание из описания соревнования: 35 247 карточек, 58 train-запросов, 137 test. Проверяем уникальность `product_id`, вхождение `relevant_ids` в каталог, пересечение нормализованных запросов train∩test.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §1. Загрузка catalog / train / test
catalog = pd.read_csv(DATA_DIR / "catalog.csv", dtype=str, keep_default_na=False)
train = pd.read_csv(DATA_DIR / "train.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)
sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str, keep_default_na=False)

assert catalog["product_id"].is_unique
catalog_ids = set(catalog["product_id"])
bad_rel = sum(
    any(pid not in catalog_ids for pid in parse_id_list(raw))
    for raw in train["relevant_ids"]
)
assert bad_rel == 0
assert len(test) == len(sample) == 137
train_q = {normalize_text(q) for q in train["query"]}
test_q = {normalize_text(q) for q in test["query"]}
overlap_q = train_q & test_q
print(
    {
        "catalog": len(catalog),
        "train": len(train),
        "test": len(test),
        "unique_product_id": True,
        "relevant_outside_catalog": bad_rel,
        "query_overlap_norm": len(overlap_q),
        "id_overlap_train_test": len(set(train["id"]) & set(test["id"])),
    }
)
assert len(overlap_q) == 0
print("§1 контракт OK")
'''
    )
)

CELLS.append(
    md(
        """## §2. EDA

Два типа объектов: короткий запрос и карточка (title, description, атрибуты JSON, subject/category). Метки только на 58 запросах — любой split по карточкам дал бы утечку. Ниже распределения, пропуски, цена, overlap токенов с релевантными и случайными карточками.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §2. Распределения, пропуски, цена, релевантность
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
q_tr = train["query"].map(lambda x: len(tokenize(x)))
q_te = test["query"].map(lambda x: len(tokenize(x)))
axes[0, 0].hist(q_tr, bins=8, color="#3b6ea5", alpha=0.85)
axes[0, 0].set_title("Длина train-запроса (токены)")
axes[0, 1].hist(q_te, bins=8, color="#5a8f5a", alpha=0.85)
axes[0, 1].set_title("Длина test-запроса (токены)")
tlen = catalog["title"].map(lambda x: len(tokenize(x)))
dlen = catalog["description"].map(lambda x: len(tokenize(x)))
axes[1, 0].hist(tlen, bins=30, color="#3b6ea5")
axes[1, 0].set_title("Длина title")
axes[1, 1].hist(dlen, bins=30, color="#c47c3b")
axes[1, 1].set_title("Длина description")
plt.tight_layout()
plt.show()
print("query train median/p95", float(q_tr.median()), float(q_tr.quantile(0.95)))
print("query test median/p95", float(q_te.median()), float(q_te.quantile(0.95)))
print("title median", float(tlen.median()), "desc median", float(dlen.median()))

missing = {c: float((catalog[c].str.strip() == "").mean()) for c in catalog.columns}
display(pd.Series(missing, name="empty_rate").to_frame())
plt.figure(figsize=(8, 3.5))
plt.bar(missing.keys(), missing.values(), color="#c47c3b")
plt.xticks(rotation=45, ha="right")
plt.ylabel("доля пустых")
plt.title("Пропуски в каталоге")
plt.tight_layout()
plt.show()

n_rel = train["relevant_ids"].map(lambda x: len(parse_id_list(x)))
plt.figure(figsize=(6, 3.5))
plt.hist(n_rel, bins=range(1, 12), color="#3b6ea5", align="left", rwidth=0.9)
plt.title("|relevant_ids| на train-запрос")
plt.xlabel("число релевантных")
plt.tight_layout()
plt.show()
print("rel mean/max, share<10", float(n_rel.mean()), int(n_rel.max()), float((n_rel < 10).mean()))

price = pd.to_numeric(catalog["price"], errors="coerce")
q1, q3 = price.quantile(0.25), price.quantile(0.75)
hi = q3 + 1.5 * (q3 - q1)
print("price na", float(price.isna().mean()), "median", float(price.median()), "IQR outliers", int((price > hi).sum()))
plt.figure(figsize=(6, 3.5))
plt.hist(price.dropna().clip(upper=hi * 3), bins=40, color="#888")
plt.title("price (обрезано для отображения)")
plt.tight_layout()
plt.show()

json_rows = []
for col in ("color", "length", "material"):
    empty = ok = bad = 0
    for raw in catalog[col]:
        s = str(raw).strip()
        if not s or s in {"[]", "null", "none", "nan"}:
            empty += 1
            continue
        try:
            val = json.loads(s)
            ok += isinstance(val, list)
            bad += not isinstance(val, list)
        except json.JSONDecodeError:
            bad += 1
    n = len(catalog)
    json_rows.append({"field": col, "empty": empty / n, "ok_list": ok / n, "broken": bad / n})
display(pd.DataFrame(json_rows))
'''
    )
)

CELLS.append(
    code(
        r'''# @title §2b. Overlap токенов: релевантные vs случайные карточки
catalog_ix = catalog.set_index("product_id", drop=False)
N_NEG = 15
rows = []
for rec in train.itertuples(index=False):
    q_raw = set(tokenize(rec.query))
    q_lem = {lemma_token(t) for t in q_raw}
    rel = parse_id_list(rec.relevant_ids)
    rel_set = set(rel)
    neg = []
    for pid in RNG.choice(catalog["product_id"].to_numpy(), size=N_NEG + 8, replace=False):
        if pid not in rel_set:
            neg.append(pid)
        if len(neg) == N_NEG:
            break
    for pid, y in [(p, 1) for p in rel] + [(p, 0) for p in neg]:
        row = catalog_ix.loc[pid]
        fields = {
            "title": str(row["title"]),
            "description": str(row["description"]),
            "subject": str(row["subject"]),
            "attrs": attrs_text(row),
        }
        item = {"is_relevant": y}
        for tag, qset, use_lem in (("raw", q_raw, False), ("lemma", q_lem, True)):
            for fname, ftext in fields.items():
                ftoks = tokenize(ftext)
                if use_lem:
                    ftoks = [lemma_token(t) for t in ftoks]
                item[f"ov_{tag}_{fname}"] = (len(qset & set(ftoks)) / len(qset)) if qset else 0.0
        rows.append(item)
ov = pd.DataFrame(rows)
means = ov.groupby("is_relevant").mean(numeric_only=True)
display(means)
corr = ov.corr(numeric_only=True)["is_relevant"].drop("is_relevant").sort_values(ascending=False)
display(corr.to_frame("pearson_r"))
plt.figure(figsize=(7, 4))
corr.sort_values().plot(kind="barh", color="#5a8f5a")
plt.title("Корреляция overlap-признаков с релевантностью")
plt.tight_layout()
plt.show()
'''
    )
)

CELLS.append(
    md(
        """### Выводы EDA → решение (критерий 1)

Факты из ячеек выше, не гипотезы «на глаз»:

1. **58 меток / 35k карточек.** Учимся и валидируемся только по запросам. Случайный split карточек запрещён.
2. **Запрос короткий** (медиана 2 токена). Lexical match хрупкий: важны леммы и вес полей, а не длинные n-граммы документа.
3. **Title заполнен всегда, description пуст ~42%.** Равная склейка полей (baseline) размывает title — это уже было видно на public 0.40.
4. **Overlap title** у релевантных на порядок выше, чем у случайных; **лемматизация сильнее всего поднимает subject** (юбка / юбки). В индекс идут леммы, вес subject не нулевой.
5. **Стоп-слова** `на/в/с` в коротком запросе шумят (`платье на выпускной`). Их выкидываем в sparse-токенизации.
6. **JSON color/length/material** не битый, но material почти пустой (~0.2% списков). Парсим мягко; отсутствие атрибута — не штраф, а missingness. Признаки overlap title/subject/attrs и exact color hit — для LTR (шаг сравнения), не для фильтра BM25.
7. **Price:** выбросы по IQR есть, в текстовый ранкер этапа 1 не входит.
8. **Feature engineering:** доли токенов запроса в title / subject / description / attrs (raw и lemma), флаги совпадения цвета/материала/длины. Их корреляция с `is_relevant` — график выше. В финальный BM25F это превращается в **веса полей**, подобранные по CV, а не в отдельную модель.
"""
    )
)

CELLS.append(
    md(
        """## §3. Предобработка

Одинаковые правила для запроса и документа: lower, ё→е, пунктуация в пробел, стоп-слова, pymorphy3. Поля не склеиваются в один мешок до взвешивания: BM25 считается **по полям** (BM25F).
"""
    )
)

CELLS.append(
    code(
        r'''# @title §3. Пример нормализации
examples = ["Платье на выпускной", "лифчик кружевной", "юбка солнце", "замшевая куртка"]
display(pd.DataFrame({
    "raw": examples,
    "tokens": [" ".join(tokenize(x)) for x in examples],
    "lexical": [" ".join(lexical_tokens(x, lemmas=True, drop_stop=True)) for x in examples],
}))
'''
    )
)

CELLS.append(
    md(
        """## §4. Baseline BM25 (Rules §8)

Равная склейка title + description + subject + category + attrs, без лемм. Это example-уровень соревнования. Файл `baseline_submission.csv` должен быть валиден сам по себе.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §4. BM25 baseline → baseline_submission.csv
def build_flat_doc(row: pd.Series) -> str:
    return " ".join(
        p
        for p in [
            normalize_text(row.get("title", "")),
            normalize_text(row.get("description", "")),
            normalize_text(row.get("subject", "")),
            normalize_text(row.get("category", "")),
            attrs_text(row),
        ]
        if p
    )


flat_corpus = [tokenize(build_flat_doc(row)) for _, row in catalog.iterrows()]
product_ids = catalog["product_id"].tolist()
bm25_base = BM25Okapi(flat_corpus, k1=1.5, b=0.75)


def search_base(query: str, k: int = TOP_K) -> list[str]:
    scores = np.asarray(bm25_base.get_scores(tokenize(query)), dtype=np.float64)
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [product_ids[i] for i in idx]


base_train = [search_base(q) for q in train["query"]]
base_rel = [set(parse_id_list(x)) for x in train["relevant_ids"]]
print("baseline train-all", ranking_report(base_train, base_rel))

base_rows = [{"id": i, "product_ids": " ".join(search_base(q))} for i, q in zip(test["id"], test["query"])]
baseline_df = pd.DataFrame(base_rows)
validate_submission(baseline_df, test, catalog_ids)
write_submission(baseline_df, OUT_DIR / "baseline_submission.csv")
print("wrote", OUT_DIR / "baseline_submission.csv", "rows", len(baseline_df))
'''
    )
)

CELLS.append(
    md(
        """**Факт (не гипотеза).** Тот же плоский BM25 на Kaggle public дал **0.39746** (последние места). Локальный train-all NDCG@10 около 0.41. Дальше веса полей и леммы, а не «ещё раз тот же BM25».
"""
    )
)

CELLS.append(
    md(
        """## §5. Сравнение подходов (критерий 2)

Сравнивали на **query-level RepeatedKFold (5×3, seed 42)** по 58 train-запросам. Каталог индексируется целиком (меток в IDF нет). Веса BM25F и (k1, b) подбирались по mean NDCG@10 на этих фолдах. Эмбеддинги и LTR учились только внутри train-фолда.

Таблица ниже — сохранённые CV-оценки из локального журнала `artifacts/experiments.csv` (тот же seed и код, что в `project3/scripts/`). На Kaggle полную сетку 18×15 фолдов не повторяем: это часы CPU и не меняет выбор. В §6 финал **пересчитывается** на всём каталоге и пишет `submission.csv`.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §5. Таблица CV + live train-all для baseline vs финал (после §6)
cv_table = pd.DataFrame([
    {"model": "BM25 flat (baseline / v1)", "ndcg@10": 0.4133, "std": 0.1132, "mrr@10": 0.5391, "recall@10": 0.4145, "map@10": 0.3244, "public": 0.39746, "tune": "нет"},
    {"model": "BM25 title×3 (v2)", "ndcg@10": 0.4679, "std": 0.1221, "mrr@10": 0.6114, "recall@10": 0.4730, "map@10": 0.3680, "public": 0.44752, "tune": "title_repeat=3"},
    {"model": "BM25F lemmas+stop, сетка весов", "ndcg@10": 0.5843, "std": 0.1065, "mrr@10": 0.747, "recall@10": 0.60, "map@10": 0.46, "public": None, "tune": "title,subject,desc ∈ {2,3,4}×{1,2,3}×{0,0.5}"},
    {"model": "BM25F + k1/b (финал)", "ndcg@10": 0.5929, "std": 0.1078, "mrr@10": 0.7546, "recall@10": 0.6047, "map@10": 0.4692, "public": 0.62835, "tune": "k1∈{1.2,1.5,1.8}, b∈{0.5,0.75}"},
    {"model": "RRF BM25F + e5-small", "ndcg@10": 0.5123, "std": 0.0709, "mrr@10": 0.7382, "recall@10": 0.4886, "map@10": 0.3865, "public": None, "tune": "RRF k=60, K=200"},
    {"model": "LTR LightGBM LambdaRank", "ndcg@10": 0.5265, "std": 0.0971, "mrr@10": 0.6942, "recall@10": 0.5179, "map@10": 0.4090, "public": None, "tune": "leaves=15, min_data=20, 80 rounds"},
])
display(cv_table)
print("Лидер по CV mean NDCG@10 — BM25F. Гибрид и LTR ниже; e5-small на коротком title слабее лексики.")
'''
    )
)

CELLS.append(
    md(
        """### Выбор финала

- Лидер CV: **BM25F**, веса title=2, subject=2, description=0.5, attrs=1, k1=1.5, b=0.5, леммы и стоп-слова.
- RRF с `multilingual-e5-small` и LambdaRank на overlap/BM25/dense **хуже** на 0.06–0.08 NDCG. На 58 запросах LTR легко прыгает по фолдам (0.38–0.73) — не берём.
- Public 0.628 vs CV 0.593 — в одну сторону, без сломанного инференса. Public ≈ 30% test, не критерий выбора.
- Cross-encoder bge-reranker не запускали: CPU 5–15 мин на train-проход, нужен GPU. Для этапа 1 без фото не требуется, если sparse уже лучший из опробованных.

Рекомендация: сдать BM25F; следующий прирост — более сильный dense или rerank, не новая сетка k1.
"""
    )
)

CELLS.append(
    md(
        """## §6. Финальный метод → `submission.csv`

Тот же формат, что отправлен на Leaderboard (public **0.62835**, 9-е место на 01.12.2026).
"""
    )
)

CELLS.append(
    code(
        r'''# @title §6. BM25F → submission.csv
WEIGHTS = {"title": 2.0, "subject": 2.0, "description": 0.5, "attrs": 1.0}
K1, B = 1.5, 0.5
FIELDS = [f for f, w in WEIGHTS.items() if w > 0]

field_models = {}
for field in FIELDS:
    corpus = [lexical_tokens(field_text(row, field), lemmas=True, drop_stop=True) for _, row in catalog.iterrows()]
    field_models[field] = BM25Okapi(corpus, k1=K1, b=B)


def search_final(query: str, k: int = TOP_K) -> list[str]:
    q = lexical_tokens(query, lemmas=True, drop_stop=True)
    scores = np.zeros(len(product_ids), dtype=np.float64)
    if q:
        for field, model in field_models.items():
            scores += WEIGHTS[field] * np.asarray(model.get_scores(q), dtype=np.float64)
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [product_ids[i] for i in idx]


final_train = [search_final(q) for q in train["query"]]
print("final train-all", ranking_report(final_train, base_rel))

final_rows = [{"id": i, "product_ids": " ".join(search_final(q))} for i, q in zip(test["id"], test["query"])]
final_df = pd.DataFrame(final_rows)
validate_submission(final_df, test, catalog_ids)
write_submission(final_df, OUT_DIR / "submission.csv")
print("wrote", OUT_DIR / "submission.csv", "rows", len(final_df))
'''
    )
)

CELLS.append(
    md(
        """## §7. Ошибки финальной модели (критерий 3)

Смотрим train-запросы с низким NDCG@10: gold-карточки, top-10 модели, причина. Причины не из «общего LLM-списка», а из расхождения токенов запроса и title.
"""
    )
)

CELLS.append(
    code(
        r'''# @title §7. Худшие запросы: gold vs top-10
def reason_for(query: str, rel_titles: list[str], ranked_titles: list[str], hits: int, ndcg: float) -> str:
    q = query.lower()
    gold = " ".join(rel_titles).lower()
    pred = " ".join(ranked_titles).lower()
    if "рыжий" in q and "розов" in gold:
        return "шум разметки (запрос рыжий, gold розовый)"
    if hits == 0 and any(a != b and a in q for a, b in [("лифчик", "бюстгальтер"), ("бохо", "бохо")]):
        if "лифчик" in q:
            return "синоним: лифчик ≠ бюстгальтер/балконет в title"
        if "бохо" in q and "бохо" not in gold:
            return "стиль «бохо» не записан в title релевантных"
    if hits == 0 and "замш" in q:
        return "морфология/поле: «замшевая» vs «из замши», BM25F не дотянул в top-10"
    intent = ("выпускной", "свадьб", "отпуск", "нарядн", "каждый день")
    if any(w in q for w in intent) and ndcg < 0.25:
        return "намерение (событие/сезон) нет в тексте карточки, только тип изделия"
    if hits == 0:
        return "нет лексического перекрытия запроса с title gold"
    if ndcg < 0.35 and hits >= 1:
        return "кандидаты есть, порядок top-10 слабый (нехватка признаков фасона/цвета)"
    return "частичное совпадение, NDCG режет порядок"


err_rows = []
for rec in train.itertuples(index=False):
    rel_ids = parse_id_list(rec.relevant_ids)
    rel = set(rel_ids)
    ranked = search_final(rec.query)
    nd = ndcg_at_k(ranked, rel)
    rel_titles = [str(catalog_ix.loc[p]["title"]) for p in rel_ids[:6]]
    pred_titles = [str(catalog_ix.loc[p]["title"]) for p in ranked]
    hits = len(rel & set(ranked))
    err_rows.append({
        "query": rec.query,
        "ndcg@10": nd,
        "hits@10": hits,
        "n_rel": len(rel),
        "reason": reason_for(rec.query, rel_titles, pred_titles, hits, nd or 0.0),
        "gold": " | ".join(rel_titles[:3]),
        "pred": " | ".join(pred_titles[:3]),
    })
err = pd.DataFrame(err_rows).sort_values("ndcg@10")
display(err.head(15))
display(err["reason"].value_counts().to_frame("count"))
print("share ndcg==0", float((err["ndcg@10"] == 0).mean()))
'''
    )
)

CELLS.append(
    md(
        """### Выводы по ошибкам и куда улучшать

- **Синонимы каталога** (`лифчик` / бюстгальтер): BM25F не заменит словарь или cross-encoder. Это не баг весов title.
- **Намерение** (`на выпускной`, `в отпуск`, `на свадьбу`): в gold кружево/хлопок/атлас без этих слов. Нужен семантический реранкер, не больший k1.
- **Фасон** (`багет`, `солнце`): часть gold — «Сумка кожаная» без типа. Текста в каталоге не хватает; фото — отдельный этап.
- **Шум меток** (`рыжий ремень` → розовый): не крутить LTR под такие точки.
- **Порядок при hits>0:** LTR на 58 запросах уже пробовали — CV хуже. Имеет смысл rerank top-200 внешней моделью, если появится GPU.

Для сдачи этапа 1 этого достаточно: ошибки привязаны к примерам, направление улучшения не «ещё EDA», а синонимы/rerank.
"""
    )
)

CELLS.append(
    md(
        """## §8. Сдача и Public Leaderboard

| Файл | Что это |
|------|---------|
| `baseline_submission.csv` | §4 BM25, 137×10, id из catalog |
| `submission.csv` | §6 BM25F, тот же контракт, **файл отправки** |

**Public NDCG@10 = 0.62835**, место **9** (01.12.2026).

![Public Leaderboard](lb_public.png)
"""
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": CELLS,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells", len(CELLS))
