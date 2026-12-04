"""Сборка notebooks/avo_IR2.ipynb."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_IR2.ipynb"
PNG = ROOT / "notebooks" / "lb_public.png"


def md(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "id": uuid.uuid4().hex[:12],
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
    }


def md_image(png: Path, title: str) -> dict:
    payload = base64.b64encode(png.read_bytes()).decode("ascii")
    return {
        "id": uuid.uuid4().hex[:12],
        "cell_type": "markdown",
        "metadata": {},
        "attachments": {"lb_public.png": {"image/png": payload}},
        "source": [
            title + "\n",
            "\n",
            "![Public Leaderboard](attachment:lb_public.png)\n",
        ],
    }


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "id": uuid.uuid4().hex[:12],
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [ln + "\n" for ln in lines],
    }


C: list[dict] = []

C.append(
    md(
        """# Ранжирование карточек каталога по поисковому запросу

**Соревнование:** [mephi-nlp-ir-task](https://www.kaggle.com/competitions/mephi-nlp-ir-task)  
**Метрика:** NDCG@10 (бинарная релевантность)  
**ФИО / группа:** Волконская Анастасия А, М25-555  
**Seed:** 42

Для каждого тестового запроса нужно вернуть 10 `product_id` из каталога.  
Внешняя разметка теста, прод-поиск Naitii и фото карточек не используются.

Данные: `catalog.csv`, `train.csv`, `test.csv` (Kaggle Input или папка `data/` рядом с ноутбуком).
"""
    )
)

C.append(
    code(
        '''# @title Зависимости с закреплёнными версиями
"""Ставим только то, чего нет в ядре. pandas/numpy не трогаем — на Kaggle они уже есть."""
import importlib
import importlib.metadata as importlib_metadata
import subprocess
import sys

PINNED = (
    ("rank-bm25==0.2.2", "rank_bm25"),
    ("pymorphy3==2.0.6", "pymorphy3"),
)
for spec, mod in PINNED:
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", spec, "-q"]
        )

for dist in (
    "pandas",
    "numpy",
    "matplotlib",
    "rank-bm25",
    "pymorphy3",
    "scikit-learn",
):
    try:
        print(dist, importlib_metadata.version(dist))
    except importlib_metadata.PackageNotFoundError:
        print(dist, "не установлен")
'''
    )
)

C.append(
    code(
        '''# @title Импорты и константы
"""Все импорты ноутбука. В остальных ячейках import нет."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymorphy3
from rank_bm25 import BM25Okapi
from sklearn.model_selection import RepeatedKFold

RANDOM_STATE = 42
TOP_K = 10
N_FOLDS = 5
N_REPEATS = 3
# Сколько нерелевантных соседей плоского BM25 брать в overlap.
N_HARD_NEG = 15
N_RAND_NEG = 15
STOPWORDS = frozenset(
    {"на", "в", "во", "с", "со", "из", "для", "и", "к", "ко", "по", "от", "до"}
)
# Отправленная комбинация; attrs в сетке не подбирали.
FIELD_WEIGHTS = {
    "title": 2.0,
    "subject": 2.0,
    "description": 0.5,
    "attrs": 1.0,
}
FIELDS = ("title", "subject", "description", "attrs")
BM25_K1 = 1.5
BM25_B = 0.5
PUNCT = re.compile(r"[^\\w\\s]+", re.UNICODE)
WS = re.compile(r"\\s+")
MORPH = pymorphy3.MorphAnalyzer()
LEMMA_CACHE: dict[str, str] = {}
RNG = np.random.default_rng(RANDOM_STATE)


def output_dir() -> Path:
    """Рабочая папка ядра: /kaggle/working либо cwd."""
    kaggle = Path("/kaggle/working")
    return kaggle if kaggle.is_dir() else Path.cwd()


OUT_DIR = output_dir()
BASELINE_PATH = OUT_DIR / "baseline_submission.csv"
SUBMIT_PATH = OUT_DIR / "submission.csv"
print("файлы ответа:", BASELINE_PATH.name, SUBMIT_PATH.name)
'''
    )
)

C.append(
    md(
        """Среда готова. `rank-bm25==0.2.2` и `pymorphy3==2.0.6` ставятся только если модуля нет; версии печатаются ячейкой выше.  
Seed 42, выдача ровно 10 id. Веса title=2, subject=2, description=0.5, attrs=1 и пара (k1=1.5, b=0.5) — это уже отправленная конфигурация; ниже её проверяем сеткой и абляцией, а не выдаём за честный CV.
"""
    )
)

C.append(
    md(
        """## Текст: нормализация и токены

Запрос короткий, карточка — смесь названия, описания и атрибутов.  
Одинаковые правила для запроса и документа нужны, чтобы BM25 сравнивал одни и те же единицы.
"""
    )
)

C.append(
    code(
        '''# @title Нормализация, токены, разбор атрибутов
"""Текстовый конвейер. Леммы кэшируются: каталог большой, анализатор один."""


def normalize_text(text: object) -> str:
    """Нижний регистр, ё→е, пунктуация в пробел."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    raw = str(text).replace("ё", "е").replace("Ё", "Е").lower().strip()
    raw = PUNCT.sub(" ", raw)
    return WS.sub(" ", raw).strip()


def tokenize(text: object) -> list[str]:
    """Пробельная токенизация после normalize_text."""
    s = normalize_text(text)
    return s.split() if s else []


def parse_attr_json(cell: object) -> list[str]:
    """JSON-список color/length/material; битая строка не роняет индекс."""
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
    """Склейка нормализованных color, length, material."""
    parts: list[str] = []
    for col in ("color", "length", "material"):
        parts.extend(parse_attr_json(row.get(col, "")))
    return " ".join(parts)


def lemma_token(token: str) -> str:
    """Нормальная форма pymorphy3 с кэшем."""
    if token in LEMMA_CACHE:
        return LEMMA_CACHE[token]
    parsed = MORPH.parse(token)
    norm = normalize_text(parsed[0].normal_form) if parsed else token
    LEMMA_CACHE[token] = norm
    return norm


def lexical_tokens(
    text: object,
    *,
    lemmas: bool = True,
    drop_stop: bool = True,
) -> list[str]:
    """Токены BM25: те же флаги, что при построении корпуса."""
    toks = tokenize(text)
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if lemmas:
        toks = [lemma_token(t) for t in toks]
        if drop_stop:
            toks = [t for t in toks if t not in STOPWORDS]
    return toks


def field_text(row: pd.Series, field: str) -> str:
    """Текст одного поля карточки, включая синтетическое attrs."""
    if field == "attrs":
        return attrs_text(row)
    return str(row.get(field, "") or "")


def parse_id_list(cell: object) -> list[str]:
    """Пробельный список id из train или submission."""
    raw = str(cell).strip() if cell is not None else ""
    return [tok for tok in raw.split() if tok]


print("текстовые функции готовы")
'''
    )
)

C.append(
    md(
        """Запрос и карточка идут через один конвейер: регистр, «ё»→«е», леммы pymorphy3, предлоги из списка.  
Атрибуты читаются как JSON-списки; битая строка даёт пустой вклад, а не падение ячейки.
"""
    )
)

C.append(
    md(
        """## Данные и контракт

Читаем три таблицы и проверяем, что по ним можно считать NDCG: уникальные карточки, релевантные id из каталога, нет пересечения запросов train и test.
"""
    )
)

C.append(
    code(
        '''# @title Поиск CSV и загрузка
"""Kaggle Input, иначе data/ рядом с ноутбуком или на уровень выше."""


def find_data_dir() -> Path:
    """Первая папка, где лежат catalog.csv и train.csv."""
    here = Path.cwd()
    candidates = [
        here / "data",
        here.parent / "data",
        Path("/kaggle/input/mephi-nlp-ir-task"),
        Path("/kaggle/input/competitions/mephi-nlp-ir-task"),
    ]
    root = Path("/kaggle/input")
    if root.is_dir():
        candidates.extend(p.parent for p in root.glob("**/catalog.csv"))
    for folder in candidates:
        cat = folder / "catalog.csv"
        trn = folder / "train.csv"
        if cat.is_file() and trn.is_file():
            return folder
    raise FileNotFoundError("не найдены catalog.csv и train.csv")


DATA_DIR = find_data_dir()
catalog = pd.read_csv(
    DATA_DIR / "catalog.csv", dtype=str, keep_default_na=False
)
train = pd.read_csv(DATA_DIR / "train.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)
print(
    "размеры: catalog=%d train=%d test=%d"
    % (len(catalog), len(train), len(test))
)
'''
    )
)

C.append(
    code(
        '''# @title Проверки контракта разметки
"""Падаем, если метки или id нельзя использовать в метрике."""
assert catalog["product_id"].is_unique
CATALOG_IDS = set(catalog["product_id"])
PRODUCT_IDS = catalog["product_id"].tolist()
n_bad = 0
for raw in train["relevant_ids"]:
    if any(pid not in CATALOG_IDS for pid in parse_id_list(raw)):
        n_bad += 1
assert n_bad == 0
train_q = {normalize_text(q) for q in train["query"]}
test_q = {normalize_text(q) for q in test["query"]}
n_q_overlap = len(train_q & test_q)
n_id_overlap = len(set(train["id"]) & set(test["id"]))
print("product_id уникальны: да")
print("relevant_ids вне каталога:", n_bad)
print("пересечение запросов train∩test:", n_q_overlap)
print("пересечение id train∩test:", n_id_overlap)
assert n_q_overlap == 0 and n_id_overlap == 0
CATALOG_IX = catalog.set_index("product_id", drop=False)
print("контракт разметки выполнен")
'''
    )
)

C.append(
    code(
        '''# @title Примеры нормализации запросов
"""Тот же конвейер, что пойдёт в BM25."""
examples = [
    "платье на выпускной",
    "платье на свадьбу подруги",
    "юбка солнце",
    "лифчик кружевной",
    "замшевая куртка",
]
rows = []
for q in examples:
    rows.append(
        {
            "query": q,
            "tokens": " ".join(tokenize(q)),
            "lemmas": " ".join(
                lexical_tokens(q, lemmas=True, drop_stop=True)
            ),
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
'''
    )
)

C.append(
    md(
        """Каталог 35247 карточек, 58 размеченных запросов, 137 тестовых.  
Все `relevant_ids` из каталога. Пересечение нормализованных запросов train∩test и пересечение `id` равны 0 — offline-метрика не смотрит на те же формулировки, что public.

Предлог «на» снимается: «платье выпускной», «платье свадьба подруга».  
«Юбка солнце» не склеивается в один токен. «Лифчик» не становится «бюстгальтер» — синонимов в конвейере нет.
"""
    )
)

C.append(
    md(
        """## EDA

Смотрим длины, дыры в полях и то, как слова запроса встречаются в релевантных карточках.  
От этого зависят веса BM25 и решение лемматизировать subject.
"""
    )
)

C.append(
    code(
        '''# @title Длины запросов и полей каталога
"""Гистограммы: короткий запрос против короткого title и длинного description."""
q_tr = train["query"].map(lambda x: len(tokenize(x)))
q_te = test["query"].map(lambda x: len(tokenize(x)))
tlen = catalog["title"].map(lambda x: len(tokenize(x)))
dlen = catalog["description"].map(lambda x: len(tokenize(x)))
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
axes[0, 0].hist(q_tr, bins=8, color="#3b6ea5")
axes[0, 0].set_title("Длина train-запроса, токены")
axes[0, 1].hist(q_te, bins=8, color="#5a8f5a")
axes[0, 1].set_title("Длина test-запроса, токены")
axes[1, 0].hist(tlen, bins=30, color="#3b6ea5")
axes[1, 0].set_title("Длина title")
axes[1, 1].hist(dlen, bins=30, color="#c47c3b")
axes[1, 1].set_title("Длина description")
plt.tight_layout()
plt.show()
print(
    "медиана / p95 train-запроса: %.1f / %.1f"
    % (float(q_tr.median()), float(q_tr.quantile(0.95)))
)
print(
    "медиана / p95 test-запроса: %.1f / %.1f"
    % (float(q_te.median()), float(q_te.quantile(0.95)))
)
print(
    "медиана / p95 title: %.1f / %.1f"
    % (float(tlen.median()), float(tlen.quantile(0.95)))
)
print(
    "медиана / p95 description: %.1f / %.1f"
    % (float(dlen.median()), float(dlen.quantile(0.95)))
)
'''
    )
)

C.append(
    md(
        """Медиана запроса — 2 токена (p95 = 4) и на train, и на test. Title ещё короче: медиана 3, p95 = 7.  
У description медиана 8, но p95 = 103: рядом лежат пустые карточки и длинные тексты.  
На паре «два слова × короткое имя» BM25 живёт за счёт редкого типа изделия. Длинное description с равным весом размоет title — это не гипотеза на будущее, сравнение description=0 / 0.5 / 1 стоит в сетке весов ниже.
"""
    )
)

C.append(
    code(
        '''# @title Пропуски, JSON-атрибуты, цена
"""Что можно индексировать, а что нельзя использовать как фильтр."""
missing = {
    col: float((catalog[col].str.strip() == "").mean())
    for col in catalog.columns
}
print("доля пустых строк по полям каталога:")
print(pd.Series(missing, name="empty_rate").round(4).to_string())

json_rows = []
for col in ("color", "length", "material"):
    empty = ok = bad = 0
    for raw in catalog[col]:
        s = str(raw).strip()
        if (not s) or s.lower() in {"[]", "null", "none", "nan"}:
            empty += 1
            continue
        try:
            val = json.loads(s)
            ok += int(isinstance(val, list))
            bad += int(not isinstance(val, list))
        except json.JSONDecodeError:
            bad += 1
    n = len(catalog)
    json_rows.append(
        {
            "field": col,
            "empty": empty / n,
            "ok_list": ok / n,
            "broken": bad / n,
        }
    )
json_df = pd.DataFrame(json_rows)
print("\\nJSON-атрибуты (доли):")
print(json_df.round(4).to_string(index=False))

price = pd.to_numeric(catalog["price"], errors="coerce")
q1, q3 = price.quantile(0.25), price.quantile(0.75)
n_out = int((price > (q3 + 1.5 * (q3 - q1))).sum())
print(
    "price: доля NaN=%.4f медиана=%.0f IQR-выбросов=%d"
    % (float(price.isna().mean()), float(price.median()), n_out)
)

plt.figure(figsize=(8, 3.2))
plt.bar(list(missing), list(missing.values()), color="#c47c3b")
plt.xticks(rotation=45, ha="right")
plt.ylabel("доля пустых")
plt.title("Пропуски в каталоге")
plt.tight_layout()
plt.show()
'''
    )
)

C.append(
    md(
        """description пуст у 41.8% карточек, category — у 4.4%. Битых JSON нет.  
Цвет как список заполнен у 15.1% карточек, длина у 6.4%, материал у 0.2%. Фильтровать выдачу по материалу нельзя. Attrs всё равно кладём в индекс с весом 1: пустое поле даёт нулевой BM25, заполненный цвет может помочь.

price без NaN, медиана 12999, IQR-выбросов 2643. Это дорогой сегмент, не битые значения. В текстовый скоринг цену не берём и карточки по ней не режем: в разметке нет бюджета.
"""
    )
)

C.append(
    code(
        '''# @title Разметка релевантности и слова запросов
"""Сколько gold на запрос и какие subject/category у этих карточек."""
n_rel = train["relevant_ids"].map(lambda x: len(parse_id_list(x)))
plt.figure(figsize=(6, 3.4))
plt.hist(n_rel, bins=range(1, 12), color="#3b6ea5", align="left", rwidth=0.9)
plt.title("|relevant_ids| на train-запрос")
plt.xlabel("число релевантных")
plt.tight_layout()
plt.show()
print(
    "|rel|: mean=%.2f max=%d доля |rel|<10=%.4f"
    % (float(n_rel.mean()), int(n_rel.max()), float((n_rel < 10).mean()))
)

rel_subj: list[str] = []
rel_cat: list[str] = []
for raw in train["relevant_ids"]:
    for pid in parse_id_list(raw):
        row = CATALOG_IX.loc[pid]
        rel_subj.append(str(row["subject"]))
        rel_cat.append(str(row["category"]))
print("топ subject среди релевантных:")
print(pd.Series(rel_subj).value_counts(normalize=True).head(8).to_string())
print("топ category среди релевантных:")
print(pd.Series(rel_cat).value_counts(normalize=True).head(8).to_string())

q_toks: list[str] = []
for q in list(train["query"]) + list(test["query"]):
    q_toks.extend(tokenize(q))
freq = pd.Series(q_toks).value_counts()
print("частые токены запросов train+test:")
print(freq.head(12).to_string())
print(
    "предлоги в запросах:",
    {w: int(freq.get(w, 0)) for w in ("на", "в", "с", "из")},
)
'''
    )
)

C.append(
    md(
        """На запрос в среднем 7 релевантных (max 10). У 63.8% запросов |rel| < 10.  
Это не ставит потолок NDCG@10 ниже единицы: IDCG берётся по min(10, |rel|), идеальная перестановка всех gold даёт 1.0. Неполнота разметки уменьшает число карточек, которые нужно найти, но не «ломает» метрику заранее — это проверяется ячейкой метрик.

Среди gold чаще subject «юбки» (12.8%) и «платья» (12.1%). Category шумнее: 6.9% пустых значений. Поэтому в финале отдельный BM25 на subject, а category не индексируем.

Частые слова запросов: «юбка» 23, «платье» 19, предлоги «с» 17, «на» 12, «в» 10. Снимать их или нет — решает абляция, а не частотный список.
"""
    )
)

C.append(
    md(
        """## Overlap токенов запроса и карточки

Нужно отделить «случайная карточка не похожа на запрос» от «сосед по BM25 тоже содержит те же слова».  
Жёсткий негатив — 15 лучших по плоскому BM25, которых нет в gold.
"""
    )
)

C.append(
    code(
        '''# @title Плоский BM25 для жёстких негативов
"""Один корпус на склейке полей, без лемм. k1=1.5, b=0.75."""


def overlap_share(qset: set[str], text: str, lemmas: bool) -> float:
    """Доля токенов запроса, встретившихся в тексте поля."""
    toks = tokenize(text)
    if lemmas:
        toks = [lemma_token(t) for t in toks]
    if not qset:
        return 0.0
    return len(qset & set(toks)) / len(qset)


flat_docs = []
for rec in catalog.itertuples(index=False):
    blob = " ".join(
        [
            normalize_text(rec.title),
            normalize_text(rec.description),
            normalize_text(rec.subject),
            normalize_text(rec.category),
            attrs_text(pd.Series(rec._asdict())),
        ]
    )
    flat_docs.append(tokenize(blob))
bm25_hard = BM25Okapi(flat_docs, k1=1.5, b=0.75)


def hard_negatives(query: str, rel: set[str], k: int) -> list[str]:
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


print("индекс для жёстких негативов: k=%d" % N_HARD_NEG)
'''
    )
)

C.append(
    code(
        '''# @title Средний overlap: gold, случайные, 15 соседей BM25
"""Случайные негативы — 15 id не из gold. Жёсткие — hard_negatives."""
rows = []
for rec in train.itertuples(index=False):
    q_raw = set(tokenize(rec.query))
    q_lem = {lemma_token(t) for t in q_raw}
    rel = parse_id_list(rec.relevant_ids)
    rel_set = set(rel)
    neg_rand = []
    for pid in RNG.choice(PRODUCT_IDS, size=N_RAND_NEG + 8, replace=False):
        if pid not in rel_set:
            neg_rand.append(pid)
        if len(neg_rand) == N_RAND_NEG:
            break
    neg_hard = hard_negatives(rec.query, rel_set, k=N_HARD_NEG)
    groups = (
        [(p, "rel") for p in rel]
        + [(p, "rand") for p in neg_rand]
        + [(p, "hard") for p in neg_hard]
    )
    for pid, grp in groups:
        row = CATALOG_IX.loc[pid]
        item = {"group": grp}
        fields = {
            "title": str(row["title"]),
            "description": str(row["description"]),
            "subject": str(row["subject"]),
            "category": str(row["category"]),
            "attrs": attrs_text(row),
        }
        for tag, qset, use_lem in (
            ("raw", q_raw, False),
            ("lemma", q_lem, True),
        ):
            for fname, ftext in fields.items():
                item["ov_%s_%s" % (tag, fname)] = overlap_share(
                    qset, ftext, use_lem
                )
        rows.append(item)

ov = pd.DataFrame(rows)
means = ov.groupby("group").mean(numeric_only=True).round(3)
print("средние overlap по группам (15 rand и 15 hard на запрос):")
print(means.to_string())
print(
    "title raw: rel=%.3f  rand=%.3f  hard=%.3f"
    % (
        means.loc["rel", "ov_raw_title"],
        means.loc["rand", "ov_raw_title"],
        means.loc["hard", "ov_raw_title"],
    )
)
print(
    "subject: raw rel=%.3f  lemma rel=%.3f"
    % (
        means.loc["rel", "ov_raw_subject"],
        means.loc["rel", "ov_lemma_subject"],
    )
)
'''
    )
)

C.append(
    md(
        """У gold доля слов запроса в title 0.656, у случайных карточек 0.011. Случайный негатив слишком лёгкий.

Жёсткие негативы — 15 соседей плоского BM25, не 10. У них overlap title 0.498: gap 0.656−0.498 есть, но это уже не порядок величины. Title отделяет gold от похожих карточек и не гарантирует порядок внутри десятки.

Леммы сильнее всего поднимают subject: 0.122 → 0.420. Category после лемм 0.253, слабее subject. Description у gold перекрывается (0.619 raw), но поле часто пустое.

Отсюда четыре отдельных Okapi: title, subject, description, attrs. Бинарных флагов цвета в скоре нет.
"""
    )
)

C.append(
    md(
        """## Метрики и поиск

NDCG@10 как на Kaggle: релевантность бинарная.  
Плоский BM25 склеивает поля. Финал — взвешенная сумма отдельных Okapi (это не классический BM25F).
"""
    )
)

C.append(
    code(
        '''# @title Метрики ранжирования
"""Бинарный NDCG/MRR/Recall/MAP@10. Запрос без релевантных в среднее не входит."""


def ndcg_at_k(ranked, relevant, k=10):
    """DCG / IDCG, IDCG по min(k, |rel|). Идеальный список gold даёт 1.0."""
    if not relevant:
        return None
    dcg = 0.0
    for i, pid in enumerate(ranked[:k]):
        if pid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(j + 2) for j in range(n_rel))
    return 0.0 if idcg <= 0 else dcg / idcg


def mrr_at_k(ranked, relevant, k=10):
    """Обратный ранг первого релевантного, иначе 0."""
    if not relevant:
        return None
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked, relevant, k=10):
    """Доля gold, попавших в top-k."""
    if not relevant:
        return None
    hits = sum(pid in relevant for pid in ranked[:k])
    return hits / len(relevant)


def ap_at_k(ranked, relevant, k=10):
    """Average precision@k."""
    if not relevant:
        return None
    hits = 0
    total = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            hits += 1
            total += hits / i
    return total / min(k, len(relevant))


def mean_fn(rankings, relevants, fn, k=10):
    """Среднее метрики по запросам с непустым relevant."""
    vals = [fn(a, b, k) for a, b in zip(rankings, relevants)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def ranking_report(rankings, relevants, k=10):
    """Сводка четырёх метрик."""
    return {
        "ndcg@%s" % k: mean_fn(rankings, relevants, ndcg_at_k, k),
        "mrr@%s" % k: mean_fn(rankings, relevants, mrr_at_k, k),
        "recall@%s" % k: mean_fn(rankings, relevants, recall_at_k, k),
        "map@%s" % k: mean_fn(rankings, relevants, ap_at_k, k),
    }


TRAIN_REL = [set(parse_id_list(x)) for x in train["relevant_ids"]]
demo = parse_id_list(train.iloc[0]["relevant_ids"])
print(
    "идеальный NDCG@10 при |rel|=%d: %.4f"
    % (len(demo), ndcg_at_k(demo, set(demo)))
)
print("запросов без релевантных:", sum(len(r) == 0 for r in TRAIN_REL))
'''
    )
)

C.append(
    code(
        '''# @title Поиск BM25 и проверка submission
"""Общий top-k по готовому Okapi и контроль формата Kaggle."""


def search_okapi(model, query_tokens, k=TOP_K):
    """Top-k id по одному BM25Okapi."""
    if query_tokens:
        scores = np.asarray(model.get_scores(query_tokens), dtype=float)
    else:
        scores = np.zeros(len(PRODUCT_IDS))
    k = min(k, len(PRODUCT_IDS))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [PRODUCT_IDS[i] for i in idx]


def search_weighted(
    field_models,
    weights,
    query,
    *,
    lemmas=True,
    drop_stop=True,
    k=TOP_K,
):
    """Линейная комбинация BM25 по полям. Токены запроса как у корпуса."""
    q = lexical_tokens(query, lemmas=lemmas, drop_stop=drop_stop)
    scores = np.zeros(len(PRODUCT_IDS), dtype=float)
    if q:
        for field, model in field_models.items():
            part = np.asarray(model.get_scores(q), dtype=float)
            scores += float(weights.get(field, 0.0)) * part
    k = min(k, len(PRODUCT_IDS))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [PRODUCT_IDS[i] for i in idx]


def write_submission(frame: pd.DataFrame, path: Path) -> None:
    """CSV без лишнего \\r, как ждёт Kaggle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\\n")


def validate_submission(sub, test_df, catalog_ids):
    """Колонки id,product_ids; порядок test; 10 уникальных id каталога."""
    if list(sub.columns) != ["id", "product_ids"]:
        raise ValueError(list(sub.columns))
    if sub["id"].tolist() != test_df["id"].tolist():
        raise ValueError("порядок id != test")
    for qid, raw in zip(sub["id"], sub["product_ids"]):
        toks = parse_id_list(raw)
        if len(toks) != TOP_K or len(set(toks)) != TOP_K:
            raise ValueError("%s: нужно %s уникальных id" % (qid, TOP_K))
        if any(t not in catalog_ids for t in toks):
            raise ValueError("%s: id вне каталога" % qid)


def file_sha256(path: Path) -> str:
    """SHA-256 файла целиком."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


print("поиск и валидация готовы")
'''
    )
)

C.append(
    md(
        """NDCG@10 бинарный. Печать выше: идеальная перестановка gold даёт 1.0 даже при |rel| < 10.  
На train пустых relevant_ids нет. Submission: порядок id как в test, ровно 10 уникальных product_id из каталога.
"""
    )
)

C.append(
    md(
        """## Baseline: плоский BM25

Обязательный простой метод: поля склеены, без лемм.  
Пишет `baseline_submission.csv` отдельно от финала.
"""
    )
)

C.append(
    code(
        '''# @title Baseline BM25 → baseline_submission.csv
"""Один корпус, токены без лемм, k1=1.5, b=0.75."""
flat_corpus = []
for rec in catalog.itertuples(index=False):
    doc = " ".join(
        p
        for p in (
            normalize_text(rec.title),
            normalize_text(rec.description),
            normalize_text(rec.subject),
            normalize_text(rec.category),
            attrs_text(pd.Series(rec._asdict())),
        )
        if p
    )
    flat_corpus.append(tokenize(doc))
BM25_BASE = BM25Okapi(flat_corpus, k1=1.5, b=0.75)
base_train = [search_okapi(BM25_BASE, tokenize(q)) for q in train["query"]]
base_rep = ranking_report(base_train, TRAIN_REL)
print("baseline на всех 58 запросах (train-all):")
print({k: round(v, 4) for k, v in base_rep.items()})

base_rows = [
    {"id": i, "product_ids": " ".join(search_okapi(BM25_BASE, tokenize(q)))}
    for i, q in zip(test["id"], test["query"])
]
baseline_df = pd.DataFrame(base_rows)
validate_submission(baseline_df, test, CATALOG_IDS)
write_submission(baseline_df, BASELINE_PATH)
reload_b = pd.read_csv(BASELINE_PATH, dtype=str, keep_default_na=False)
validate_submission(reload_b, test, CATALOG_IDS)
print(
    "baseline_submission.csv строк=%d sha256=%s"
    % (len(reload_b), file_sha256(BASELINE_PATH))
)
'''
    )
)

C.append(
    md(
        """Плоский BM25 на всех 58 запросах: NDCG@10 **0.4126**, MRR@10 **0.5380**, Recall@10 **0.4136**, MAP@10 **0.3238**.  
Файл перечитан с диска, 137 строк. Поля с равным весом, без лемм: морфология «юбка/юбки» не совпадает, пустое description размывает title.
"""
    )
)

C.append(
    md(
        """## Взвешенный BM25 по полям

Индекс на каталоге не учится на запросах. Учить нечего: подбираем только линейные веса полей.  
Сетка на всех 58 запросах оптимистична. Честная оценка процедуры подбора — вложенный цикл: на каждом внешнем фолде веса выбираются по остальным запросам и проверяются на отложенных.
"""
    )
)

C.append(
    code(
        '''# @title Корпуса полей и индекс финала
"""Сырые строки полей один раз, затем токены под леммы и стоп-слова."""
FIELD_RAW = {f: [] for f in FIELDS}
for rec in catalog.itertuples(index=False):
    series = pd.Series(rec._asdict())
    FIELD_RAW["title"].append(str(rec.title or ""))
    FIELD_RAW["subject"].append(str(rec.subject or ""))
    FIELD_RAW["description"].append(str(rec.description or ""))
    FIELD_RAW["attrs"].append(attrs_text(series))


def corpus_fields(lemmas: bool, drop_stop: bool) -> dict:
    """Токены каждого поля для всего каталога."""
    out = {}
    for field in FIELDS:
        out[field] = [
            lexical_tokens(text, lemmas=lemmas, drop_stop=drop_stop)
            for text in FIELD_RAW[field]
        ]
    return out


def models_from(corp: dict, k1: float, b: float) -> dict:
    """Четыре BM25Okapi с общей парой (k1, b)."""
    return {
        field: BM25Okapi(docs, k1=k1, b=b) for field, docs in corp.items()
    }


# Основной корпус: леммы, без предлогов.
CORP_LEMMA_STOP = corpus_fields(lemmas=True, drop_stop=True)
FIELD_MODELS = models_from(CORP_LEMMA_STOP, BM25_K1, BM25_B)
print("поля", list(FIELD_MODELS), "k1", BM25_K1, "b", BM25_B)
'''
    )
)

C.append(
    code(
        '''# @title Кэш скоров полей и сетка весов, включая description=0
"""Индекс фиксирован. Меняется только линейная комбинация на 58 запросах."""


def cache_field_scores(models, queries, lemmas=True, drop_stop=True):
    """Для каждого запроса — вектор BM25 по каждому полю."""
    cached = []
    for q in queries:
        q_tok = lexical_tokens(q, lemmas=lemmas, drop_stop=drop_stop)
        parts = {}
        for field, model in models.items():
            if q_tok:
                parts[field] = np.asarray(
                    model.get_scores(q_tok), dtype=float
                )
            else:
                parts[field] = np.zeros(len(PRODUCT_IDS))
        cached.append(parts)
    return cached


def rank_from_parts(parts, weights, k=TOP_K):
    """Top-k по сумме w_field * score_field."""
    scores = np.zeros(len(PRODUCT_IDS), dtype=float)
    for field, w in weights.items():
        if field in parts and w:
            scores += w * parts[field]
    k = min(k, len(PRODUCT_IDS))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [PRODUCT_IDS[i] for i in idx]


def ndcg_weights(cached, weights, rels):
    """Средний NDCG@10 для набора весов."""
    pred = [rank_from_parts(p, weights) for p in cached]
    return mean_fn(pred, rels, ndcg_at_k)


CACHED = cache_field_scores(FIELD_MODELS, train["query"])
WEIGHT_GRID = []
for tw in (1.0, 2.0, 3.0):
    for sw in (1.0, 2.0):
        for dw in (0.0, 0.5, 1.0):
            WEIGHT_GRID.append(
                {
                    "title": tw,
                    "subject": sw,
                    "description": dw,
                    "attrs": 1.0,
                }
            )

grid_rows = []
for w in WEIGHT_GRID:
    nd = ndcg_weights(CACHED, w, TRAIN_REL)
    grid_rows.append(
        {
            "title": w["title"],
            "subject": w["subject"],
            "desc": w["description"],
            "train_all_ndcg": round(nd, 4),
        }
    )
grid_df = pd.DataFrame(grid_rows).sort_values(
    "train_all_ndcg", ascending=False
)
print("сетка весов на всех 58 запросах (оптимистичная оценка):")
print(grid_df.head(8).to_string(index=False))
print("...")
print(grid_df.tail(3).to_string(index=False))
chosen_row = grid_df[
    (grid_df.title == 2)
    & (grid_df.subject == 2)
    & (grid_df.desc == 0.5)
].iloc[0]
zero_row = grid_df[
    (grid_df.title == 2)
    & (grid_df.subject == 2)
    & (grid_df.desc == 0.0)
].iloc[0]
print("отправленные веса title=2 subject=2 desc=0.5:", float(chosen_row.train_all_ndcg))
print("те же веса, description=0:", float(zero_row.train_all_ndcg))
print("лучший ряд сетки:\\n", grid_df.iloc[0].to_string())
'''
    )
)

C.append(
    md(
        """Сетка на всех 58 запросах — подбор, не проверка. Лучшая строка совпала с отправленной: title=2, subject=2, description=0.5, NDCG **0.5933**.  
Тот же каркас с description=0 даёт **0.4840**, с description=1.0 — **0.5653**. Выкидывать описание целиком хуже, чем держать его с малым весом; равный вес с title уже вредит. Attrs всегда 1.0. k1 и b в этой сетке не перебираются.
"""
    )
)

C.append(
    code(
        '''# @title Вложенный подбор весов по запросам
"""Внешний RepeatedKFold 5×3. На train-запросах фолда — сетка, на val — оценка.
Индекс каталога общий: утечки по документам нет, утечка была бы только в выборе весов."""
splitter = RepeatedKFold(
    n_splits=N_FOLDS,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
)
idx = np.arange(len(train))
nested = []
picked = []
for tr, va in splitter.split(idx):
    rel_tr = [TRAIN_REL[i] for i in tr]
    cache_tr = [CACHED[i] for i in tr]
    best_w, best_nd = None, -1.0
    for w in WEIGHT_GRID:
        nd = ndcg_weights(cache_tr, w, rel_tr)
        if nd > best_nd:
            best_nd, best_w = nd, w
    rel_va = [TRAIN_REL[i] for i in va]
    cache_va = [CACHED[i] for i in va]
    nested.append(ndcg_weights(cache_va, best_w, rel_va))
    picked.append(
        (best_w["title"], best_w["subject"], best_w["description"])
    )

nested = np.asarray(nested)
print(
    "вложенный подбор весов, held-out NDCG@10: mean=%.4f std=%.4f"
    % (float(nested.mean()), float(nested.std(ddof=1)))
)
print("какие веса побеждали на внутренних фолдах:")
print(Counter(picked).most_common())
print(
    "доля фолдов с отправленной тройкой (2, 2, 0.5): %.3f"
    % (picked.count((2.0, 2.0, 0.5)) / len(picked))
)
'''
    )
)

C.append(
    md(
        """После подбора весов на других запросах held-out NDCG@10 **0.5747 ± 0.1047**. Это оценка процедуры выбора весов, не разброс уже готовой модели.  
Тройка (2, 2, 0.5) победила на **10 из 15** внешних фолдов, (1, 2, 0.5) — на пяти. Отправленные веса — самый частый выбор, не единственный оптимум на 58 запросах.
"""
    )
)

C.append(
    code(
        '''# @title Финал на train и submission.csv
"""Те же веса, что отправлены на public. Токены: леммы, без предлогов."""
final_train = [
    search_weighted(FIELD_MODELS, FIELD_WEIGHTS, q) for q in train["query"]
]
final_rep = ranking_report(final_train, TRAIN_REL)
print("финал, все 58 запросов (train-all, после фиксации весов):")
print({k: round(v, 4) for k, v in final_rep.items()})

final_rows = [
    {
        "id": i,
        "product_ids": " ".join(
            search_weighted(FIELD_MODELS, FIELD_WEIGHTS, q)
        ),
    }
    for i, q in zip(test["id"], test["query"])
]
final_df = pd.DataFrame(final_rows)
validate_submission(final_df, test, CATALOG_IDS)
write_submission(final_df, SUBMIT_PATH)
reload_f = pd.read_csv(SUBMIT_PATH, dtype=str, keep_default_na=False)
validate_submission(reload_f, test, CATALOG_IDS)
sha = file_sha256(SUBMIT_PATH)
print("submission.csv строк=%d" % len(reload_f))
print("sha256=%s" % sha)

matched = False
for folder in (Path.cwd(), Path.cwd().parent, DATA_DIR.parent):
    cand = folder / "submission_v4.csv"
    if cand.is_file():
        print(
            "SHA-256 совпал с submission_v4.csv:",
            file_sha256(cand) == sha,
        )
        matched = True
        break
if not matched:
    print("submission_v4.csv в среде нет, сверка пропущена")
'''
    )
)

C.append(
    md(
        """На всех 58 запросах после фиксации весов: NDCG@10 **0.5933**, MRR@10 **0.7554**, Recall@10 **0.6049**, MAP@10 **0.4696**. Это верхняя планка на той же выборке, что сетка; честнее смотреть held-out **0.5747**.  
`submission.csv` перечитан, 137 строк. Если в среде есть `submission_v4.csv`, хеши совпали; на Kaggle этого файла нет — это ожидаемо.
"""
    )
)

C.append(
    md(
        """## Абляции и разброс по подвыборкам

Чтобы прирост над baseline не сваливать «на всё сразу», меняем по одному: леммы, стоп-слова, вес description, параметр b.  
Разброс по RepeatedKFold для уже выбранной модели — это не CV выбора гиперпараметров, а насколько NDCG прыгает от состава 58 запросов.
"""
    )
)

C.append(
    code(
        '''# @title Абляции: леммы, стоп-слова, веса, b
"""Каждая строка отличается от финала одним решением. Метрика — train-all NDCG@10."""


def train_ndcg(models, weights, lemmas, drop_stop):
    """NDCG@10 на 58 запросах для заданного индекса и токенизации."""
    pred = [
        search_weighted(
            models,
            weights,
            q,
            lemmas=lemmas,
            drop_stop=drop_stop,
        )
        for q in train["query"]
    ]
    return mean_fn(pred, TRAIN_REL, ndcg_at_k)


# Дополнительные корпуса только для абляции.
print("строим корпуса без лемм и со стоп-словами...")
corp_raw = corpus_fields(lemmas=False, drop_stop=True)
corp_keep_stop = corpus_fields(lemmas=True, drop_stop=False)
m_nolemma = models_from(corp_raw, BM25_K1, BM25_B)
m_keep_stop = models_from(corp_keep_stop, BM25_K1, BM25_B)
m_b075 = models_from(CORP_LEMMA_STOP, BM25_K1, 0.75)

w_equal = {f: 1.0 for f in FIELDS}
w_no_desc = dict(FIELD_WEIGHTS)
w_no_desc["description"] = 0.0

ablation = [
    (
        "финал: леммы, без стоп, веса 2/2/0.5/1, b=0.5",
        train_ndcg(FIELD_MODELS, FIELD_WEIGHTS, True, True),
    ),
    (
        "как финал, description=0",
        train_ndcg(FIELD_MODELS, w_no_desc, True, True),
    ),
    (
        "как финал, равные веса полей",
        train_ndcg(FIELD_MODELS, w_equal, True, True),
    ),
    (
        "как финал, но b=0.75",
        train_ndcg(m_b075, FIELD_WEIGHTS, True, True),
    ),
    (
        "как финал, но без лемм",
        train_ndcg(m_nolemma, FIELD_WEIGHTS, False, True),
    ),
    (
        "как финал, но стоп-слова оставляем",
        train_ndcg(m_keep_stop, FIELD_WEIGHTS, True, False),
    ),
    (
        "плоский BM25 (baseline)",
        base_rep["ndcg@10"],
    ),
]
abl_df = pd.DataFrame(ablation, columns=["конфигурация", "train_all_ndcg"])
abl_df["train_all_ndcg"] = abl_df["train_all_ndcg"].round(4)
print(abl_df.to_string(index=False))
'''
    )
)

C.append(
    code(
        '''# @title Разброс NDCG по подвыборкам запросов
"""Модель уже зафиксирована. RepeatedKFold только перемешивает 58 оценок."""


def per_query_ndcg(rankings):
    """NDCG@10 по каждому train-запросу."""
    vals = []
    for ranked, rel in zip(rankings, TRAIN_REL):
        v = ndcg_at_k(ranked, rel)
        vals.append(0.0 if v is None else v)
    return np.asarray(vals, dtype=float)


def subsample_mean_std(scores):
    """Mean и std средних по val-фолдам зафиксированных per-query скоров."""
    splitter = RepeatedKFold(
        n_splits=N_FOLDS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )
    means = []
    for _, va in splitter.split(np.arange(len(scores))):
        means.append(float(scores[va].mean()))
    arr = np.asarray(means)
    return float(arr.mean()), float(arr.std(ddof=1))


base_q = per_query_ndcg(base_train)
fin_q = per_query_ndcg(final_train)
b_m, b_s = subsample_mean_std(base_q)
f_m, f_s = subsample_mean_std(fin_q)
delta = fin_q - base_q
boot = []
for _ in range(1000):
    take = RNG.integers(0, len(delta), size=len(delta))
    boot.append(float(delta[take].mean()))
boot = np.asarray(boot)

cmp = pd.DataFrame(
    [
        {
            "модель": "плоский BM25",
            "train_all": round(base_rep["ndcg@10"], 4),
            "подвыборки_mean": round(b_m, 4),
            "подвыборки_std": round(b_s, 4),
        },
        {
            "модель": "взвешенный BM25 (финал)",
            "train_all": round(final_rep["ndcg@10"], 4),
            "подвыборки_mean": round(f_m, 4),
            "подвыборки_std": round(f_s, 4),
        },
    ]
)
print(cmp.to_string(index=False))
print(
    "парный сдвиг train-all: mean=%.4f  доля bootstrap>0=%.3f"
    % (float(delta.mean()), float((boot > 0).mean()))
)
print(
    "это не сравнение с другими семействами моделей "
    "и не оценка выбора гиперпараметров"
)
'''
    )
)

C.append(
    md(
        """От baseline 0.4126 до финала 0.5933 путь не один. Поля без лемм уже дают **0.5089**; леммы добавляют ещё ~0.08. Стоп-слова почти ничего не меняют (**0.5860** против 0.5933), b=0.75 тоже (**0.5847**).  
Равные веса полей **0.5242**, description=0 — **0.4840**: и раздельные поля, и малый вес описания нужны оба.

Колонка «подвыборки_mean» у финала **0.5929 ± 0.1078** — разброс NDCG по случайным группам запросов у уже выбранной модели. Это не CV выбора весов. Другие семейства моделей здесь не считались.
"""
    )
)

C.append(
    md(
        """## Ошибки финала

Смотрим 58 train-запросов. Пороги берём из квантилей этой же выборки, не из списка id.  
Отдельно печатаем «свадьбу» и «юбку солнце»: в gold ли первый результат, есть ли слово запроса в тексте gold.
"""
    )
)

C.append(
    code(
        '''# @title Пороги причин: квантили NDCG и overlap
"""Сначала считаем признаки, потом режем по квантилям, без ручных id."""
INTENT_STEMS = ("выпускной", "свадьб", "отпуск", "нарядн", "вечеринк")


def first_hit_rank(ranked, rel):
    """Позиция первого gold, с единицы; нет в выдаче — None."""
    for i, pid in enumerate(ranked, start=1):
        if pid in rel:
            return i
    return None


def gold_blob(rel_ids):
    """Склейка title+description+subject и список color у gold."""
    titles = []
    colors = []
    for pid in rel_ids:
        row = CATALOG_IX.loc[pid]
        titles.extend(
            [str(row["title"]), str(row["description"]), str(row["subject"])]
        )
        colors.extend(parse_attr_json(row.get("color", "")))
    return " ".join(titles), colors


feat_rows = []
for rec, ranked in zip(train.itertuples(index=False), final_train):
    rel_ids = parse_id_list(rec.relevant_ids)
    rel = set(rel_ids)
    nd = ndcg_at_k(ranked, rel) or 0.0
    q_lem = set(lexical_tokens(rec.query, lemmas=True, drop_stop=True))
    blob, gold_colors = gold_blob(rel_ids)
    gold_lem = set(lexical_tokens(blob, lemmas=True, drop_stop=True))
    ov = (len(q_lem & gold_lem) / len(q_lem)) if q_lem else 0.0
    feat_rows.append(
        {
            "query": rec.query,
            "ndcg": nd,
            "overlap": ov,
            "hits": len(rel & set(ranked[:TOP_K])),
            "rank1": first_hit_rank(ranked, rel),
        }
    )
feat = pd.DataFrame(feat_rows)
print("квантили NDCG@10:")
print(feat["ndcg"].quantile([0.25, 0.5, 0.75]).round(4).to_string())
print("квантили overlap лемм с gold:")
print(feat["overlap"].quantile([0.25, 0.5, 0.75]).round(4).to_string())
print("доля NDCG=0: %.4f" % float((feat.ndcg == 0).mean()))
print("доля overlap < 0.15: %.4f" % float((feat.overlap < 0.15).mean()))

WEAK_NDCG = float(feat["ndcg"].quantile(0.25))
LOW_OV = 0.15
print("порог слабого порядка = 1-й квартиль NDCG = %.4f" % WEAK_NDCG)
print(
    "порог «почти нет общих лемм» = %.2f "
    "(ниже него %.0f запросов)"
    % (LOW_OV, float((feat.overlap < LOW_OV).sum()))
)
'''
    )
)

C.append(
    code(
        '''# @title Классификация ошибок по признакам
"""Правила: ситуация нет в gold; низкий overlap; цвет; нет в top-10."""


def classify_row(query, rel_ids, ranked):
    """Одна причина на запрос, по уже посчитанным порогам."""
    rel = set(rel_ids)
    nd = ndcg_at_k(ranked, rel) or 0.0
    hits = len(rel & set(ranked[:TOP_K]))
    q_lem = set(lexical_tokens(query, lemmas=True, drop_stop=True))
    blob, gold_colors = gold_blob(rel_ids)
    gold_lem = set(lexical_tokens(blob, lemmas=True, drop_stop=True))
    ov = (len(q_lem & gold_lem) / len(q_lem)) if q_lem else 0.0
    rank1 = first_hit_rank(ranked, rel)
    q_low = normalize_text(query)
    gold_low = normalize_text(blob)
    intent_q = [w for w in INTENT_STEMS if w in q_low]
    intent_missing = [w for w in intent_q if w not in gold_low]
    q_color = [
        t
        for t in tokenize(query)
        if t
        in {"рыжий", "черный", "белый", "синий", "красный", "розовый"}
    ]
    color_mismatch = False
    if q_color and gold_colors:
        gold_c = {lemma_token(x) for x in gold_colors}
        color_mismatch = all(
            lemma_token(c) not in gold_c and c not in " ".join(gold_colors)
            for c in q_color
        )
    if intent_missing and nd < WEAK_NDCG:
        reason = "ситуация в запросе, в gold нет (%s)" % ",".join(
            intent_missing
        )
    elif hits == 0 and ov < LOW_OV:
        reason = "почти нет общих лемм с gold"
    elif color_mismatch and hits == 0:
        reason = "цвет запроса не совпал с color у gold"
    elif hits == 0:
        reason = "нет gold в top-10"
    elif rank1 is not None and rank1 <= 10 and nd < WEAK_NDCG:
        reason = "gold в top-10, NDCG ниже 1-го квартиля"
    elif nd >= WEAK_NDCG:
        reason = "gold в top-10, NDCG не ниже 1-го квартиля"
    else:
        reason = "прочее"
    return {
        "query": query,
        "ndcg@10": nd,
        "hits@10": hits,
        "n_rel": len(rel),
        "overlap_gold": round(ov, 3),
        "rank1": rank1 if rank1 is not None else -1,
        "reason": reason,
    }


err = pd.DataFrame(
    [
        classify_row(
            rec.query, parse_id_list(rec.relevant_ids), ranked
        )
        for rec, ranked in zip(train.itertuples(index=False), final_train)
    ]
).sort_values("ndcg@10")
print("худшие 12 запросов:")
print(
    err.head(12)[
        ["query", "ndcg@10", "hits@10", "n_rel", "rank1", "reason"]
    ].to_string(index=False)
)
print("\\nсчётчик причин, все 58:")
print(err["reason"].value_counts().to_string())
'''
    )
)

C.append(
    code(
        '''# @title Разбор «свадьба», «солнце», «выпускной», «рыжий ремень»
"""Печатаем факты, которые можно проверить: rank1 ∈ gold, стема в тексте gold, subject топа."""


def inspect_query(query: str) -> None:
    """Сводка по одному train-запросу финальной модели."""
    recs = train[train["query"] == query]
    if recs.empty:
        print("нет запроса:", query)
        return
    rec = recs.iloc[0]
    rel_ids = parse_id_list(rec["relevant_ids"])
    rel = set(rel_ids)
    ranked = search_weighted(FIELD_MODELS, FIELD_WEIGHTS, query)
    blob, colors = gold_blob(rel_ids)
    gold_low = normalize_text(blob)
    nd = ndcg_at_k(ranked, rel) or 0.0
    rank1_id = ranked[0]
    rank1_title = str(CATALOG_IX.loc[rank1_id]["title"])
    rank1_subj = str(CATALOG_IX.loc[rank1_id]["subject"])
    print("=" * 60)
    print("запрос:", query)
    print(
        "NDCG@10=%.4f  hits=%d/%d  rank1_in_gold=%s"
        % (nd, len(rel & set(ranked[:TOP_K])), len(rel), rank1_id in rel)
    )
    print("rank1 title:", rank1_title)
    print("rank1 subject:", rank1_subj)
    for stem in ("свадьб", "солнц", "выпускн", "рыж", "багет"):
        if stem in normalize_text(query) or stem in gold_low:
            print(
                "стебель «%s»: в запросе=%s  в тексте gold=%s"
                % (
                    stem,
                    stem in normalize_text(query),
                    stem in gold_low,
                )
            )
    if colors:
        print("color у gold:", colors)
    print("gold titles:", " | ".join(
        str(CATALOG_IX.loc[p]["title"]) for p in rel_ids[:4]
    ))
    print("pred titles:", " | ".join(
        str(CATALOG_IX.loc[p]["title"]) for p in ranked[:4]
    ))
    pred_subj = [
        str(CATALOG_IX.loc[p]["subject"]) for p in ranked[:10]
    ]
    print("subject в top-10:", Counter(pred_subj).most_common())


for q in (
    "платье на свадьбу подруги",
    "юбка солнце",
    "платье на выпускной",
    "рыжий ремень",
    "сумка багет",
):
    inspect_query(q)
'''
    )
)

C.append(
    md(
        """1-й квартиль NDCG на 58 запросах — **0.3953**; overlap лемм с gold у квартилей равен 1.0, ниже 0.15 только один запрос («лифчик»).  
Счётчик: 43 запроса не ниже квартиля, 8 — gold в десятке при NDCG < 0.3953, два нуля без попадания, по одному на цвет / пустой overlap / «выпускной» / «отпуск» / «нарядный».

«Платье на свадьбу подруги»: NDCG **0.3904**, hits **1/4**, первый результат — gold («Маджеста»), стебель «свадьб» в тексте gold **есть**. Это не отсутствующая ситуация на карточке, а неполный набор gold в десятке.

«Юбка солнце»: NDCG **0.4372**, hits **2/5**, **первая карточка релевантна** («Поцелуй солнца»). В top-10 восемь платьев и две юбки: слово «солнце» уводит в платья с юбкой-солнце, хотя тип в запросе — юбка.

«Платье на выпускной»: стебель «выпускн» в gold нет, rank1 не из gold, NDCG 0.106. «Рыжий ремень»: hits 0, color gold — розовый. Дальше полезнее синонимы (лифчик / бюстгальтер), чем новая сетка k1.
"""
    )
)

C.append(
    md(
        """## Сдача

Два файла: плоский BM25 и взвешенный BM25 по полям.  
Снимок public-лидерборда встроен в следующую ячейку (файл на диск Kaggle класть не нужно).
"""
    )
)

C.append(
    code(
        '''# @title Контроль файлов ответа
"""Ещё раз читаем CSV. Пути не печатаем — на Kaggle и локально имена одни."""
print("baseline_submission.csv существует:", BASELINE_PATH.is_file())
print("submission.csv существует:", SUBMIT_PATH.is_file())
print("baseline sha256:", file_sha256(BASELINE_PATH))
print("submit sha256:", file_sha256(SUBMIT_PATH))
print(
    "строк baseline/submit:",
    len(pd.read_csv(BASELINE_PATH)),
    len(pd.read_csv(SUBMIT_PATH)),
)
'''
    )
)

if PNG.is_file():
    C.append(
        md_image(
            PNG,
            "Public Leaderboard, 01.12.2026: 0.62835, 9-е место. "
            "Картинка вложена в ноутбук.",
        )
    )
else:
    C.append(md("Снимок лидерборда `lb_public.png` не найден при сборке."))

C.append(
    md(
        """Оба CSV на месте, по 137 строк. Финал выбран по абляциям и вложенному подбору весов внутри sparse-семейства.  
Public 0.62835 на снимке — контроль отправленного файла, не критерий отбора конфигурации внутри этой тетрадки.
"""
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": C,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells", len(C))
