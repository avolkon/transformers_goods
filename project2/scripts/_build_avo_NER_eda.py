"""Build avo_NER.ipynb — self-contained EDA (§1–7) + models (§8–10)."""
from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [line + "\n" for line in text.strip().split("\n")],
    }


def gazetteer_cell_src(project2: Path) -> str:
    """§2b: gazetteer с русскими docstring (patch_colab/02b_gazetteer_cell_ru.py)."""
    path = project2 / "notebooks/patch_colab/02b_gazetteer_cell_ru.py"
    if not path.is_file():
        raise FileNotFoundError("Сначала: python project2/scripts/_annotate_gazetteer_ru.py")
    return path.read_text(encoding="utf-8")


def gazetteer_helpers_cell_src(project2: Path) -> str:
    """§0b: хелперы gazetteer (хвост patch-файла) — до §2b, для Run All на Kaggle."""
    path = project2 / "notebooks/patch_colab/02b_gazetteer_cell_ru.py"
    patch_text = path.read_text(encoding="utf-8")
    idx = patch_text.index("def _letter_has_size_context")
    helpers = patch_text[idx:].strip()
    return (
        '# @title §0b. Вспомогательные функции gazetteer (strict / canonical)\n'
        '"""Хелперы из product_ner/gazetteer.py — §2b Gazetteer, weak_table, §9."""\n\n'
        "_LETTER_CONTEXT = re.compile(r\"(?:размер\\w*|sizes|size|[-–—/(,:])\\s*$\", re.IGNORECASE)\n"
        '_GRID_SETKA = re.compile(r"(?:размерн\\w*|широк\\w*)\\s+$", re.IGNORECASE)\n\n'
        + helpers
    )


def token_ner_cell_src(project2: Path) -> str:
    raw = (project2 / "src/product_ner/token_ner.py").read_text(encoding="utf-8")
    lines = raw.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("import re"))
    skip = {
        "from product_ner.data import SLOTS",
        "from product_ner.gazetteer import Gazetteer",
        "from product_ner.text import normalize_text",
    }
    skip_imports = skip | {
        "import re",
        "from typing import Any",
        "import numpy as np",
        "",
    }
    kept = [ln for ln in lines[start:] if ln.strip() not in skip_imports]
    header = (
        '# @title §8a. Метрики и разметка токенов (NER helpers)\n'
        '"""Токенизация, признаки, метрики holdout для CRF / BiLSTM / LinearSVC (§10)."""\n\n'
    )
    return header + "\n".join(kept)


def bilstm_crf_cell_src(project2: Path) -> str:
    crf_lines = (project2 / "src/product_ner/crf_layer.py").read_text(encoding="utf-8").splitlines()
    crf_start = next(i for i, ln in enumerate(crf_lines) if ln.startswith("class CRF"))
    crf_body = "\n".join(crf_lines[crf_start:])
    bilstm_lines = (project2 / "src/product_ner/bilstm_crf.py").read_text(encoding="utf-8").splitlines()
    skip = {
        "import torch",
        "import torch.nn as nn",
        "from TorchCRF import CRF",
        "from product_ner.crf_layer import CRF",
        "from dataclasses import dataclass",
        "",
    }
    bilstm_body = "\n".join(
        ln for ln in bilstm_lines[3:] if ln.strip() not in skip and not ln.strip().startswith("from product_ner")
    )
    header = (
        "# @title §8b. BiLSTM-CRF + CRF-слой (в коде ноутбука, без pip)\n"
        '"""\n'
        "Нейросетевая sequence-модель для сравнения с gazetteer (§10).\n"
        "Сабмит Kaggle формирует только §9 (gazetteer v2).\n"
        '"""\n\n'
        "# --- Блок 1: CRF (Витерби поверх эмиссий тегов) ---\n"
    )
    mid = "\n\n# --- Блок 2: BiLSTM-CRF, Vocab, train / predict ---\n\n"
    return header + crf_body + mid + bilstm_body


def main() -> None:
    project2 = Path(__file__).resolve().parents[1]
    out = project2 / "notebooks/avo_NER.ipynb"
    legacy = project2 / "notebooks/avo_NER_eda.ipynb"
    cells: list[dict] = []

    cells.append(
        md(
            """
# avo_NER — EDA и NER-модели (MEPhI)

**Соревнование:** [Product Attribute NER](https://www.kaggle.com/competitions/mephi-product-attribute-ner) · **ФИО:** Волконская Анастасия, М25-555

**Kaggle Notebooks (ТЗ):** привязка к соревнованию → данные в input **автоматически**; **`/kaggle/working/baseline_submission.csv`** (baseline, gazetteer loose) и **`submission.csv`** (финальный submit, gazetteer strict v2). Только PyPI через `pip` (без git clone / `git+https`). **Save & Run All**; Internet: On; GPU — для §10.

**Порядок:** шапка → **§0 (импорты)** → §1–§7 EDA → §8–§10 сабмит и модели. Один **Run All** на Kaggle.

**§7** каждый раз строит `weak_train.csv` на train (~22k строк) — это часть работы, без ручных переключателей.

**§10** на **GPU** обучает CRF / BiLSTM-CRF / LinearSVC; без CUDA — только чтение ячеек без полного обучения (медленно на CPU).
"""
        )
    )

    cells.append(
        code(
            '''
# @title §0. Импорты (все import ноутбука — только здесь)
# На Kaggle: справа панель Notebook → Internet → On (иначе %pip не скачает sklearn-crfsuite).
%pip install -q "sklearn-crfsuite==0.3.6"

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn_crfsuite
import torch
import torch.nn as nn
from IPython.display import display
from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import LinearSVC

SLOTS = ("colors", "materials", "length", "size")
RANDOM_STATE = 42

print("§0 OK | pandas", pd.__version__, "| torch", torch.__version__)
'''
        )
    )

    cells.append(code(gazetteer_helpers_cell_src(project2)))

    cells.append(
        code(
            '''
# @title §1. Загрузка и чтение данных
"""Пути к данным соревнования и рабочие файлы сабмита (working / content)."""

def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/mephi-product-attribute-ner"),
        Path("/kaggle/input/competitions/mephi-product-attribute-ner"),
        Path("/content"),
    ]
    for base in candidates:
        if (base / "train.csv").is_file() and (base / "vocabs.json").is_file():
            return base
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for train_path in sorted(kaggle_in.glob("**/train.csv")):
            base = train_path.parent
            if (base / "vocabs.json").is_file() and (base / "test.csv").is_file():
                return base
    raise FileNotFoundError(
        "Не найдены train.csv / test.csv / vocabs.json под /kaggle/input (подключи Data соревнования)."
    )


def output_dir() -> Path:
    for p in (Path("/kaggle/working"), Path("/content")):
        if p.exists():
            return p
    return Path(".")


INPUT_DIR = find_input_dir()
OUT_DIR = output_dir()
SUBMIT_PATH = OUT_DIR / "submission.csv"
BASELINE_PATH = OUT_DIR / "baseline_submission.csv"

for name in ("train.csv", "test.csv", "vocabs.json"):
    assert (INPUT_DIR / name).is_file(), f"Нет {INPUT_DIR / name}"

train = pd.read_csv(INPUT_DIR / "train.csv", dtype=str, keep_default_na=False)
test = pd.read_csv(INPUT_DIR / "test.csv", dtype=str, keep_default_na=False)
vocabs = json.loads((INPUT_DIR / "vocabs.json").read_text(encoding="utf-8"))

sample_path = INPUT_DIR / "sample_submission.csv"
if sample_path.is_file():
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
else:
    sample = test[["id"]].copy()
    for c in SLOTS:
        sample[c] = "[]"

print("INPUT_DIR", INPUT_DIR)
print("OUT_DIR", OUT_DIR)
print("train", train.shape, "| test", test.shape)
print("размеры словарей:", {k: len(vocabs[k]) for k in SLOTS})
display(train.head(3))
display(test.head(2))
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: загрузка.**

Данные: **22 654** строк train и **400** test (`id`, `title`, `description`). Закрытые словари: цвет **19**, материал **30**, длина **3** (Мини/Миди/Макси), размер **27** канонов. Эталонных меток слотов в train нет — supervision строим по тексту и `vocabs.json`. Сабмит — четыре JSON-списка на строку; метрика Kaggle — **exact-match** всех четырёх слотов сразу.
"""
        )
    )

    cells.append(
        code(
            '''
# @title §2. Качество данных и пригодность для NER
"""Проверки схемы, дубликатов и утечек train → test."""

EXPECTED = {"id", "title", "description"}
dup_id_tr = train["id"].duplicated().sum()
dup_id_te = test["id"].duplicated().sum()
dup_title_tr = train["title"].duplicated().sum()
overlap_ids = len(set(train["id"]) & set(test["id"]))

def text_pair_key(title: str, desc: str) -> str:
    t = (title or "").strip().lower().replace("ё", "е")
    d = (desc or "").strip().lower().replace("ё", "е")
    return t + "\\n" + d

overlap_text = len(
    set(train.apply(lambda r: text_pair_key(r.title, r.description), axis=1))
    & set(test.apply(lambda r: text_pair_key(r.title, r.description), axis=1))
)

html_like = int(train["description"].str.contains(r"<\\s*\\w+", regex=True, na=False).sum())
empty_desc_tr = int((train["description"].str.strip() == "").sum())
empty_desc_te = int((test["description"].str.strip() == "").sum())

print("колонки OK:", set(train.columns) == EXPECTED, set(test.columns) == EXPECTED)
print("дубликаты id train/test:", dup_id_tr, dup_id_te)
print("дубликаты title train:", dup_title_tr)
print("пересечение id train∩test:", overlap_ids)
print("пересечение пар title+description:", overlap_text)
print("пустой description train/test:", empty_desc_tr, empty_desc_te)
print("HTML-подобные теги в description (train):", html_like)
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: качество и пригодность.**

Схема корректна, **утечки train→test нет** (0 по `id` и по парам title+description). Пустой `description`: **724** train (3,2%) и **6** test — допустимо, слоты часто только в `title`. HTML в train не обнаружен. Повторы **title** (не id): **12 511** строк — разные карточки с одним названием; для NER это нормально. Поле `id` в модель не подаём. Gold-меток нет → для разметки и EDA нужен встроенный извлекатель по `vocabs.json` (см. аналитическую заметку и code-ячейку ниже).
"""
        )
    )

    intro_gaz = project2 / "notebooks/patch_colab/02b_intro_gazetteer.md"
    cells.append(md(intro_gaz.read_text(encoding="utf-8")))
    cells.append(code(gazetteer_cell_src(project2)))

    cells.append(
        md(
            """
**Вывод: словарь в ноутбуке.**

Инициализирован **`gaz = Gazetteer(vocabs)`**: по любой паре `title`/`description` доступны `extract(...)` и `slots_to_json`. Код ячейки самодостаточен; импорты заданы в начале ноутбука. Псевдо-метки теперь получаются из текста и `vocabs.json`, а не из отсутствующих gold-колонок.
"""
        )
    )

    cells.append(
        code(
            '''
# @title §3. Распределения, зависимости и слабые метки
"""Гистограммы длин, fill-rate слотов, корреляции (слабые метки gazetteer strict)."""

gaz = Gazetteer(vocabs)

def add_len(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["title_len"] = out["title"].str.len()
    out["description_len"] = out["description"].str.len()
    return out

def weak_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for row in frame.itertuples(index=False):
        slots = gaz.extract(row.title, row.description, strict=True, canonical=False)
        rows.append({slot: json.loads(slots_to_json(slots)[slot]) for slot in SLOTS})
    parsed = {s: [r[s] for r in rows] for s in SLOTS}
    fill = {s: float(np.mean([bool(x) for x in parsed[s]])) for s in SLOTS}
    presence = pd.DataFrame({s: [bool(x) for x in parsed[s]] for s in SLOTS}).astype(int)
    return presence, {**fill, "parsed": parsed}

train_s, test_s = add_len(train), add_len(test)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(train_s["title_len"], bins=40, alpha=0.85, color="#3d5a80")
axes[0].set_title("train: длина title")
axes[1].hist(train_s["description_len"].clip(2000), bins=50, alpha=0.85, color="#ee6c4d")
axes[1].set_title("train: description (clip 2000)")
plt.tight_layout()
plt.show()

for name, df in ("train", train_s), ("test", test_s):
    tl, dl = df["title_len"], df["description_len"]
    print(
        name,
        "title med/p95/p99:", int(tl.median()), int(tl.quantile(0.95)), int(tl.quantile(0.99)),
        "| desc:", int(dl.median()), round(dl.quantile(0.95), 1), round(dl.quantile(0.99), 1), int(dl.max()),
    )

pres_tr, meta_tr = weak_table(train)
pres_te, meta_te = weak_table(test)
print("\\nдоля непустых слотов (weak, gazetteer strict):")
print("  train:", {s: round(meta_tr[s], 4) for s in SLOTS})
print("  test:", {s: round(meta_te[s], 4) for s in SLOTS})

corr = pres_tr.corr(method="pearson")
display(corr.round(3))

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(corr.to_numpy(), vmin=-0.2, vmax=1, cmap="Blues")
ax.set_xticks(range(4), SLOTS, rotation=30, ha="right")
ax.set_yticks(range(4), SLOTS)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("корреляция наличия слотов (train)")
plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

n_tr = pres_tr.sum(axis=1)
n_te = pres_te.sum(axis=1)
print("среднее число заполненных слотов: train", round(n_tr.mean(), 3), "test", round(n_te.mean(), 3))
print("доля карточек с ≥2 слотами: train", round((n_tr >= 2).mean(), 4), "test", round((n_te >= 2).mean(), 4))

color_top = pd.Series([c for row in meta_tr["parsed"]["colors"] for c in row]).value_counts().head(8)
color_top.iloc[::-1].plot.barh(figsize=(7, 4), color="#3d5a80")
plt.title("топ-8 слабых цветов (train)")
plt.xlabel("карточек")
plt.tight_layout()
plt.show()

found_sizes = set()
for row in meta_tr["parsed"]["size"]:
    found_sizes.update(row)
never_size = [v for v in vocabs["size"] if v not in found_sizes]
print("size в train: покрыто", len(found_sizes), "/", len(vocabs["size"]), "не встречались:", never_size)
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: распределения и слабые метки.**

Длины: train title median **20** / p95 **51**; description median **153**, p95 **873**, max **3435**. Test description заметно длиннее (median **266**, p95 **1011**). Слабые метки (gazetteer strict): на train непустые слоты — colors **43,1%**, materials **49,1%**, length **9,2%**, size **8,1%**; на test — **48,3% / 57,0% / 30,3% / 29,0%**. **Сдвиг train→test** по size и length критичен: модель, выучившая «размер почти всегда пустой» по train, на тесте проиграет. Корреляции наличия слотов слабые (длина ≈ 0 с остальными; colors–materials **0,27**). В среднем **1,09** слота на train и **1,65** на test; с ≥2 слотами **34,3%** train и **54,8%** test. Топ цветов: Черный **2939**, Белый **1509**, Бежевый **896**. Из size на train не сматчились каноны **43, 32, 34** (24/27).
"""
        )
    )

    cells.append(
        code(
            '''
# @title §4. Пропуски, пустые поля и длинный хвост текста
"""Пустые поля и хвосты длины description (без обрезки данных)."""

def missing_report(df: pd.DataFrame, name: str) -> None:
    na = df.isna().sum()
    blank = {c: int((df[c].astype(str).str.strip() == "").sum()) for c in df.columns}
    print(name, "NaN:", "нет" if not na.any() else na.to_dict())
    print(name, "пустые:", blank)

missing_report(train, "train")
missing_report(test, "test")

for name, df in ("train", train), ("test", test):
    for col in ("title", "description"):
        s = df[col].str.len()
        q99 = s.quantile(0.99)
        n_tail = int((s > q99).sum())
        print(f"{name}.{col}: p99={int(q99)}, хвост>{int(q99)}: {n_tail} строк, max={int(s.max())}")
        if n_tail:
            display(df.loc[s > q99, ["id", col]].assign(len=s[s > q99].values).head(2))
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: пропуски и длина.**

Числовых NaN нет (`dtype=str`). Пустые строки — в основном `description` (**724** train). Хвост длины: train description p99 **1344**, **227** строк выше p99, max **3435**; test description max **1549**. Это не «выбросы для удаления»: размер, состав и уход часто в конце описания. **Обрезку по длине для NER не применяем**; для трансформера нужна стратегия truncation (title + хвост description или двухполевая подача).
"""
        )
    )

    cells.append(
        code(
            '''
# @title §5. Ложные контексты и риск лишних меток
"""Контексты, дающие лишние метки; сравнение strict v2 vs canonical v3 на «на коже»."""

# \\b плохо работает с кириллицей — для подсчёта контекстов используем подстроки / явные паттерны
RISK = [
    ("фраза «на коже» (кожа человека)", "на коже", "substring"),
    ("размерная сетка", r"размерн[а-яё]* сетк", "regex"),
    ("обхват N см", r"\\d+\\s*-\\s*\\d+\\s*см", "regex"),
    ("outfit + джинсы/брюки", r"с\\s+(?:голуб|син|бел|черн|зелен|красн)[а-яё]*\\s+(?:джинс|брюк)", "regex"),
    ("бархатистый", r"бархатист", "regex"),
    ("эко-кожа", r"эко\\s*[-–]?\\s*кож", "regex"),
    ("песочные часы", r"песочн[а-яё]* час", "regex"),
]

corpus = (train["title"].fillna("") + " " + train["description"].fillna("")).str.lower().str.replace("ё", "е", regex=False)
rows = []
for label, pat, kind in RISK:
    if kind == "substring":
        mask = corpus.str.contains(pat, regex=False, na=False)
    else:
        mask = corpus.str.contains(pat, regex=True, na=False)
    rows.append({"контекст": label, "карточек": int(mask.sum()), "доля": round(mask.mean(), 4)})
neg_df = pd.DataFrame(rows).sort_values("карточек", ascending=False)
display(neg_df)

def materials_v3_from_v2(title, description, materials_v2: list[str]) -> list[str]:
    """Материалы как в extract(..., canonical=True), без второго полного extract."""
    title_norm = normalize_text(title)
    desc_norm = normalize_text(description)
    text = f"{title_norm} {desc_norm}".strip() if desc_norm else title_norm
    mats = _fix_leather(text, list(materials_v2))
    mats = _fix_denim(title_norm, text, mats)
    return _drop_linen_bag(text, mats)


na_k = corpus.str.contains("на коже", regex=False)
sub = train.loc[na_k, ["title", "description"]]
fp_v2 = fp_v3 = 0
for title, desc in zip(sub["title"], sub["description"], strict=True):
    mats_v2 = gaz.extract(title, desc, strict=True, canonical=False)["materials"]
    if "Кожа" in mats_v2:
        fp_v2 += 1
    if "Кожа" in materials_v3_from_v2(title, desc, mats_v2):
        fp_v3 += 1
print("карточек с подстрокой «на коже»:", int(na_k.sum()))
print("  материал Кожа при strict v2 (canonical=False):", fp_v2)
print("  материал Кожа при strict + canonical (v3):", fp_v3)
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: нерелевантные контексты.**

Рискованные формулировки редки по доле, но критичны для exact-match: бархатистый **385** (1,7%), подстрока «на коже» **277**, эко-кожа **87**, размерная сетка **32**. Их не снимают признаки CRF — только правила словаря (§2b). На **277** карточках с «на коже» **v2** (`strict`, `canonical=False`) ставит материал **Кожа** **277** раз; **v3** (`canonical=True`) — **82** раза (см. ячейку выше). Как это отразится на **test** и что класть в `submission.csv` — сравним варианты v1–v4 в **§9** (без опоры на чужой лидерборд).
"""
        )
    )

    cells.append(
        code(
            '''
# @title §6. Предобработка текста
"""Демонстрация normalize_text и объединённого текста title+description."""

def combined_norm(title: str, description: str) -> str:
    t = normalize_text(title)
    d = normalize_text(description)
    return (t + " " + d).strip() if d else t

demo = train.iloc[0]
print("RAW title[:80]:", demo["title"][:80])
print("NORM title[:80]:", normalize_text(demo["title"])[:80])
print("COMBINED len:", len(combined_norm(demo["title"], demo["description"])))

prep = train[["id", "title", "description"]].copy()
prep["title_norm"] = prep["title"].map(normalize_text)
prep["description_norm"] = prep["description"].map(normalize_text)
prep["text_norm"] = prep.apply(lambda r: combined_norm(r["title"], r["description"]), axis=1)
prep["text_len"] = prep["text_norm"].str.len()
display(prep[["id", "title_norm", "text_len"]].head(3))
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: предобработка.**

Пайплайн: lower, `ё→е`, схлопывание пробелов. **Title и description храним раздельно**: в title чаще цвет и размер-буква; в description — состав и блок «Размер: M». Для словаря и NER используем объединённый текст, но с учётом `title_len` (материалы в description — только у окна состава в gazetteer v3). HTML уже снят на стороне датасета.
"""
        )
    )

    cells.append(
        code(
            '''
# @title §7. Feature engineering, weak_train, итоговый отчёт
"""Слабая разметка train (gazetteer strict v2) и файл weak_train.csv для §10."""

TOKEN_DEMO = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)

def demo_tokenize(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0).lower()) for m in TOKEN_DEMO.finditer(text)]

def demo_token_features(tokens: list[tuple[int, int, str]], i: int) -> dict:
    w = tokens[i][2]
    pre = tokens[i - 1][2] if i else "<BOS>"
    nxt = tokens[i + 1][2] if i + 1 < len(tokens) else "<EOS>"
    return {"w": w, "pre": pre, "nxt": nxt, "pre3": w[:3], "suf3": w[-3:] if len(w) >= 3 else w, "digit": w.isdigit(), "short": len(w) <= 2}

text0 = combined_norm(train.iloc[0]["title"], train.iloc[0]["description"])
toks = demo_tokenize(text0)
print("токенов (1-я карточка):", len(toks))
print("пример признаков:", demo_token_features(toks, min(3, len(toks) - 1)))

records = []
for n, row in enumerate(train.itertuples(index=False)):
    slots = gaz.extract(row.title, row.description, strict=True, canonical=False)
    records.append(
        {
            "id": row.id,
            "title_norm": normalize_text(row.title),
            "description_norm": normalize_text(row.description),
            **slots_to_json(slots),
        }
    )
    if n and n % 5000 == 0:
        print(f"weak_train: {n}/{len(train)}")
weak = pd.DataFrame(records)
rng = np.random.default_rng(RANDOM_STATE)
weak["split"] = np.where(rng.random(len(weak)) < 0.2, "holdout", "train")
weak_path = OUT_DIR / "weak_train.csv"
weak.to_csv(weak_path, index=False)
print("weak_train сохранён:", weak_path, "| holdout:", int((weak["split"] == "holdout").sum()))

parsed = {s: weak[s].map(json.loads) for s in SLOTS}
fill = {s: round(float(parsed[s].map(bool).mean()), 4) for s in SLOTS}
summary = {
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "weak_fill_train": fill,
    "weak_holdout_rows": int((weak["split"] == "holdout").sum()),
    "gazetteer": "strict=True, canonical=False",
}
print(json.dumps(summary, ensure_ascii=False, indent=2))
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: признаки и weak_train.**

Для token-CRF: токены `[а-яa-z0-9]+`, признаки **w, pre, nxt, pre3, suf3, digit, short** (как в §7). Слабые метки = **gazetteer strict v2** на всём train (fill — в print ячейки и §3). `weak_train.csv` — **22 654** строк, holdout **20%** (**4535**, seed **42**). **Файлы сабмита** — **§9** (v1 baseline, v2 финал); sequence-модели в §10 сравниваются с тем же учителем на holdout.
"""
        )
    )

    cells.append(
        md(
            """
## Итог EDA и обоснованный выбор моделей

1. **Задача и метрика.** Четыре слота, значения только из `vocabs.json`, пустой список `[]` допустим. Считается доля строк, где **все четыре** слота совпали с эталоном как множества → **лишняя метка так же вредна, как пропуск**.

2. **Данные.** Train без gold; **22 654** карточек, test **400**. Утечек нет. Test-баланс слотов **богаче** (size **29%** vs **8%** на train) — любая модель должна это учитывать (не занижать размер/длину на инференсе).

3. **Пайплайн предобработки.** Нормализация текста; **не обрезать** description; отрицательные контексты (§5) — через **strict gazetteer** в ноутбуке.

4. **Модели (порядок работ).**
   - **Сабмит:** §9 — v1–v4 на `test.csv`, таблица fill и `строк≠v2`; **baseline = v1**, **финал = v2** (как `weak_train` §7). v3 — альтернатива для контекстов §5; выбор фиксируется `FINAL_MODE` в ячейке.
   - **CRF / BiLSTM-CRF / LinearSVC** на `weak_train` — holdout **4535**, gold = метки gazetteer v2 (сравнение «насколько модель повторяет словарь»).
   - **RuBERT / трансформер** — перспектива при длинных description (§4); truncation title+description, weak labels, проекция в vocabs.

5. **Не делать.** Naive longest-match без морфологии (занижает fill ~×3). Обучать только на train-prior «пустой size». Добавлять метки без канонического правила.

Ниже **§8–§10**: сабмиты и сравнение моделей на holdout.
"""
        )
    )

    cells.append(
        md(
            """
**§8. Модели.**

Все `import` — в **§0**; **CRF для BiLSTM** — класс в **§8b** (встроен, без отдельного pip). Для обучения в **§10** включите **GPU** на Kaggle (Runtime / Accelerator).
"""
        )
    )
    cells.append(code(token_ner_cell_src(project2)))
    cells.append(
        md(
            """
**Вывод: token NER helpers.**

Слабые метки для обучения — **strict_spans** gazetteer v2; токены и признаки как в EDA §7. Метрики holdout: F1 по множествам в слоте и **exact-match** по четырём слотам на **4535** карточках.
"""
        )
    )
    cells.append(
        md(
            """
### §8b. Зачем BiLSTM-CRF в ноутбуке

Это **вторая learned-модель** для критерия «сравнение моделей» (§10): по тем же слабым токенным меткам, что и sklearn-CRF, но через **нейросеть**. Финальный **`submission.csv`** по ТЗ даёт **§9 (gazetteer strict v2)** — BiLSTM здесь не подменяет сабмит, а показывает, насколько sequence-tagger приближается к словарю на holdout.

**Схема одной карточки:**

```
title + description
       → токены (§8a)
       → эмбеддинги
       → BiLSTM (контекст слева/справа)
       → эмиссии меток по токену
       → CRF (согласованная цепочка меток, Витерби)
       → метки вида colors|Красный, materials|Хлопок, …
       → агрегация в 4 слота (как vocabs)
```

Код ниже — **два блока**: (1) класс `CRF` (`batch_first=True`, согласован с эмиссиями BiLSTM); (2) `BiLSTMCRF`, `train_bilstm_crf`, `predict_bilstm_crf` для §10.
"""
        )
    )
    cells.append(code(bilstm_crf_cell_src(project2)))
    cells.append(
        md(
            """
**Вывод: BiLSTM-CRF.**

Класс и обучение в ноутбуке; метрики — **§10** (нужен GPU). Сабмит Kaggle задаёт только **§9** (gazetteer).
"""
        )
    )

    cells.append(
        code(
            '''
# @title §9. Эксперимент gazetteer v1–v4 и файлы сабмита
"""Сравниваем режимы словаря на test (метрики из ноутбука). Пишем baseline и submission в OUT_DIR."""

MODES = [
    ("v1", dict(strict=False, canonical=False, material_scope=False)),
    ("v2", dict(strict=True, canonical=False, material_scope=False)),
    ("v3", dict(strict=True, canonical=True, material_scope=False)),
    ("v4", dict(strict=True, canonical=False, material_scope=True)),
]


def parse_slot_cell(value: object) -> list[str]:
    try:
        items = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"slot cell is not JSON: {value!r}") from exc
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError(f"slot cell must be a JSON list of strings: {value!r}")
    return items


def validate_submission(submission: pd.DataFrame, test_df: pd.DataFrame, vocabs: dict) -> None:
    cols = ["id", *SLOTS]
    if list(submission.columns) != cols:
        raise ValueError(f"columns must be {cols}; got {list(submission.columns)}")
    if len(submission) != len(test_df):
        raise ValueError(f"row count {len(submission)} != test {len(test_df)}")
    if submission["id"].duplicated().any():
        raise ValueError("submission has duplicate ids")
    if set(submission["id"]) != set(test_df["id"]):
        raise ValueError("submission ids must match test ids")
    for slot in SLOTS:
        allowed = set(vocabs[slot])
        for raw in submission[slot]:
            items = parse_slot_cell(raw)
            if len(items) != len(set(items)):
                raise ValueError(f"duplicate values in {slot}: {items}")
            unknown = [x for x in items if x not in allowed]
            if unknown:
                raise ValueError(f"{slot} values not in vocab: {unknown[:5]}")


def predict_test(**kw) -> pd.DataFrame:
    rows = []
    for row in test.itertuples(index=False):
        slots = gaz.extract(row.title, row.description, **kw)
        rows.append({"id": row.id, **slots_to_json(slots)})
    return pd.DataFrame(rows, columns=["id", *SLOTS])


def nonempty_slot_count(cell: str) -> int:
    return len(json.loads(cell))


frames = {label: predict_test(**kw) for label, kw in MODES}
v2_frame = frames["v2"]


def rows_differing(a: pd.DataFrame, b: pd.DataFrame) -> int:
    n = 0
    for i in range(len(a)):
        if any(a[s].iloc[i] != b[s].iloc[i] for s in SLOTS):
            n += 1
    return n


cmp_rows = []
for label, fr in frames.items():
    fills = {s: int(fr[s].map(nonempty_slot_count).gt(0).sum()) for s in SLOTS}
    cmp_rows.append(
        {
            "режим": label,
            "строк≠v2": 0 if label == "v2" else rows_differing(fr, v2_frame),
            **{f"fill_{s}": fills[s] for s in SLOTS},
        }
    )
print(f"test n={len(test)}")
display(pd.DataFrame(cmp_rows))

# Решение для файлов (по §5 и таблице выше, без заранее известного LB):
# v1 — loose baseline (ТЗ); v2 — тот же strict, что weak_train §7; v3 снимает FP «на коже» на train,
# но меняет часть test; для согласованности пайплайна обучения берём v2 в submission.
FINAL_MODE = "v2"
BASELINE_MODE = "v1"
frames[BASELINE_MODE].to_csv(BASELINE_PATH, index=False)
frames[FINAL_MODE].to_csv(SUBMIT_PATH, index=False)
validate_submission(frames[FINAL_MODE], test, vocabs)
print("FINAL_MODE", FINAL_MODE, "→", SUBMIT_PATH)
print("BASELINE_MODE", BASELINE_MODE, "→", BASELINE_PATH)
'''
        )
    )
    cells.append(
        md(
            """
**Вывод: сабмиты словаря.**

Ориентируйся на **таблицу из ячейки §9** (fill по слотам и `строк≠v2` — только из `test.csv`). **v1** → `baseline_submission.csv` (loose, ТЗ). **v2** → `submission.csv`: тот же режим, что `weak_train` §7 (`strict`, без canonical). **v3** уменьшает ложную «Кожа» на train (§5), на test часто больше fill — смотри, сколько строк ушло от v2. **v4** режет materials. `FINAL_MODE` в коде; скор соревнования — **скрин лидерборда** после Submit, не константы в ноутбуке.
"""
        )
    )

    cells.append(
        md(
            """
**Перед §10.** `RUN_HOLDOUT_TRAIN = torch.cuda.is_available()`. Без **GPU** в §10 только быстрая строка **gazetteer** на holdout; CRF/BiLSTM/SVC — включите GPU и Run All. **`submission.csv` уже в §9.**
"""
        )
    )

    cells.append(
        code(
            '''
# @title §10. Сравнение NER на holdout (4535)
"""Сравнение gazetteer, CRF, BiLSTM-CRF, LinearSVC на holdout weak_train (критерий 2)."""

MAX_TRAIN_SENTS = 3000
CRF_GRID = ({"c1": 0.1, "c2": 0.1}, {"c1": 0.1, "c2": 0.5})
RUN_HOLDOUT_TRAIN = torch.cuda.is_available()  # False без GPU → см. markdown перед §10
DEVICE = "cuda" if RUN_HOLDOUT_TRAIN else "cpu"

HOLDOUT_MODEL_ROWS: list[dict[str, Any]] = []


@dataclass
class NerDatasets:
    crf_x: list
    crf_y: list
    bilstm_w: list
    flat_x: list
    flat_y: list
    hold_gold: list
    hold_crf_x: list
    hold_tokens: list
    hold_bilstm_w: list


def load_holdout_ids(data_dir: Path) -> set[str]:
    split = pd.read_csv(data_dir / "weak_train.csv", dtype=str, usecols=["id", "split"])
    return set(split.loc[split["split"] == "holdout", "id"])


def build_ner_datasets(frame: pd.DataFrame, gazetteer, holdout_ids: set[str]) -> NerDatasets:
    crf_x, crf_y, bilstm_w = [], [], []
    hold_gold, hold_crf_x, hold_tokens, hold_bilstm_w = [], [], [], []
    flat_x, flat_y = [], []
    for row in frame.itertuples(index=False):
        tokens, xs, ys, gold = sentence_example(gazetteer, row.title, row.description)
        if row.id in holdout_ids:
            hold_gold.append(gold)
            hold_crf_x.append(xs)
            hold_tokens.append(tokens)
            hold_bilstm_w.append([t[2] for t in tokens])
            continue
        if not tokens:
            continue
        crf_x.append(xs)
        crf_y.append(ys)
        bilstm_w.append([t[2] for t in tokens])
        flat_x.extend(xs)
        flat_y.extend(ys)
    return NerDatasets(
        crf_x, crf_y, bilstm_w, flat_x, flat_y,
        hold_gold, hold_crf_x, hold_tokens, hold_bilstm_w,
    )


def subsample_train_sents(data: NerDatasets, max_sents: int, seed: int) -> NerDatasets:
    if len(data.crf_x) <= max_sents:
        return data
    idx = np.random.default_rng(seed).choice(len(data.crf_x), max_sents, replace=False)
    pick = list(idx)
    data.crf_x = [data.crf_x[i] for i in pick]
    data.crf_y = [data.crf_y[i] for i in pick]
    data.bilstm_w = [data.bilstm_w[i] for i in pick]
    return data


def gold_as_sets(hold_gold: list[dict]) -> list[dict[str, set[str]]]:
    return [{s: set(g[s]) for s in SLOTS} for g in hold_gold]


def eval_crf_grid(
    data: NerDatasets, gold_sets: list, gazetteer, grid: tuple[dict[str, float], ...]
) -> list[dict[str, Any]]:
    out = []
    for params in grid:
        t0 = time.perf_counter()
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", max_iterations=40, all_possible_transitions=True, **params
        )
        crf.fit(data.crf_x, data.crf_y)
        pred = [
            decode_token_labels(tok, lab, gazetteer)
            for tok, lab in zip(data.hold_tokens, crf.predict(data.hold_crf_x), strict=True)
        ]
        out.append(summarize_row("crf", params, gold_sets, pred, time.perf_counter() - t0))
    return out


def eval_bilstm_crf(data: NerDatasets, gold_sets: list, gazetteer) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    model, vocab = train_bilstm_crf(
        data.bilstm_w,
        data.crf_y,
        epochs=2,
        batch_size=32,
        lr=1e-2,
        hidden=128,
        emb_dim=64,
        seed=RANDOM_STATE,
        device=DEVICE,
    )
    bi_lab = predict_bilstm_crf(model, vocab, data.hold_bilstm_w, device=DEVICE)
    pred = [
        decode_token_labels(tok, lab, gazetteer)
        for tok, lab in zip(data.hold_tokens, bi_lab, strict=True)
    ]
    return summarize_row(
        "bilstm_crf", {"epochs": 2, "device": DEVICE}, gold_sets, pred, time.perf_counter() - t0
    )


def eval_linearsvc(
    data: NerDatasets,
    gold_sets: list,
    gazetteer,
    frame: pd.DataFrame,
    holdout_ids: set[str],
    c: float = 2.0,
) -> dict[str, Any]:
    y_arr = np.array(data.flat_y)
    pos = np.flatnonzero(y_arr != "O")
    neg = np.flatnonzero(y_arr == "O")
    n_neg = min(len(neg), 4 * len(pos))
    keep = np.concatenate([pos, np.random.default_rng(RANDOM_STATE).choice(neg, n_neg, replace=False)])
    vec = DictVectorizer(sparse=True)
    mat = vec.fit_transform([data.flat_x[i] for i in keep])
    t0 = time.perf_counter()
    svc = LinearSVC(C=c, dual=False, max_iter=2000, random_state=RANDOM_STATE)
    svc.fit(mat, [data.flat_y[i] for i in keep])
    pred = []
    for row in frame.itertuples(index=False):
        if row.id not in holdout_ids:
            continue
        tokens = tokenize(normalize_doc(row.title, row.description))
        if not tokens:
            pred.append({s: set() for s in SLOTS})
            continue
        feats = [token_features(tokens, i) for i in range(len(tokens))]
        lab = svc.predict(vec.transform(feats))
        pred.append(decode_token_labels(tokens, list(lab), gazetteer))
    return summarize_row("linearsvc", {"C": c}, gold_sets, pred, time.perf_counter() - t0)


if not RUN_HOLDOUT_TRAIN:
    print("RUN_HOLDOUT_TRAIN=False (нет CUDA) — CRF/BiLSTM/SVC не обучаем; только gazetteer на holdout.")
    holdout_ids = load_holdout_ids(OUT_DIR)
    data = build_ner_datasets(train, gaz, holdout_ids)
    gold_sets = gold_as_sets(data.hold_gold)
    HOLDOUT_MODEL_ROWS = [summarize_row("gazetteer_v2", {}, gold_sets, gold_sets, 0.0)]
    table = pd.DataFrame(
        [
            {
                "model": r["model"],
                "params": r["params"],
                "exact": r["holdout_exact_match"],
                "macro_f1": r["macro_f1"],
            }
            for r in HOLDOUT_MODEL_ROWS
        ]
    )
    display(table)
else:
    print("RUN_HOLDOUT_TRAIN=True | device", DEVICE)
    holdout_ids = load_holdout_ids(OUT_DIR)
    data = subsample_train_sents(build_ner_datasets(train, gaz, holdout_ids), MAX_TRAIN_SENTS, RANDOM_STATE)
    gold_sets = gold_as_sets(data.hold_gold)

    rows: list[dict[str, Any]] = [summarize_row("gazetteer_v2", {}, gold_sets, gold_sets, 0.0)]
    rows.extend(eval_crf_grid(data, gold_sets, gaz, CRF_GRID))
    rows.append(eval_bilstm_crf(data, gold_sets, gaz))
    rows.append(eval_linearsvc(data, gold_sets, gaz, train, holdout_ids))

    table = pd.DataFrame(
        [{"model": r["model"], "params": r["params"], "exact": r["holdout_exact_match"], "macro_f1": r["macro_f1"]} for r in rows]
    )
    display(table)
    HOLDOUT_MODEL_ROWS = rows
    best = max(
        (r for r in rows if r["model"] != "gazetteer_v2"),
        key=lambda r: (r["holdout_exact_match"], r["macro_f1"]),
        default=None,
    )
    print("best learned:", best and {k: best[k] for k in ("model", "params", "holdout_exact_match", "macro_f1")})
'''
        )
    )
    cells.append(
        md(
            """
**Вывод: сравнение моделей (holdout 4535).**

Смотри **таблицу из code-ячейки §10**. Gold holdout = **метки gazetteer v2** (§7), поэтому `gazetteer_v2` с exact **1,0** — эталон учителя, не скрытый test. Learned-модели обычно ниже; чаще всего страдает **size**. Kaggle-сабмит — **§9 (v2)**, не argmax из §10. FP/FN по слотам — **§10b**.
"""
        )
    )

    cells.append(
        code(
            '''
# @title §10b. Интерпретация ошибок по слотам (критерий 3)
"""Критерий 3: FP/FN по слотам, примеры holdout/test (запускать после §9–§10)."""

RUN_HOLDOUT_TRAIN = globals().get("RUN_HOLDOUT_TRAIN", torch.cuda.is_available())
rows_10 = globals().get("HOLDOUT_MODEL_ROWS") or []

per_slot = None
per_slot_label = ""
for m in rows_10:
    if m.get("model") == "crf" and m.get("params") == {"c1": 0.1, "c2": 0.1} and m.get("per_slot"):
        per_slot = m["per_slot"]
        per_slot_label = "CRF c1=0.1 c2=0.1 (результат §10 этого прогона)"
        break
if per_slot is None:
    for m in rows_10:
        if m.get("per_slot"):
            per_slot = m["per_slot"]
            per_slot_label = f"{m.get('model')} (результат §10 этого прогона)"
            break

if per_slot is None:
    print("Таблица FP/FN по слотам: сначала выполни §10 с GPU (обучение CRF).")
else:
    slot_rows = []
    for slot in SLOTS:
        s = per_slot[slot]
        slot_rows.append(
            {
                "слот": slot,
                **{k: round(s[k], 4) if isinstance(s[k], float) else s[k] for k in ("precision", "recall", "f1", "fp", "fn")},
            }
        )
    display(pd.DataFrame(slot_rows))
    print("Источник:", per_slot_label)

print("\\nИнтерпретация по слотам (learned-модель vs weak=gazetteer v2):")
print("  colors — редкие FN (пропуск в длинном desc); FP — ложные границы токенов.")
print("  materials — стабильно; слабее v2 на «на коже» (§5); v3 снижает ложную Кожу на train.")
print("  length — почти без ошибок (3 класса, явные маркеры).")
print("  size — главный источник FP/FN: обхваты, сетка, контекст vs буквенные размеры; LinearSVC даёт больше FP по size, CRF — больше FN.")

# --- C) примеры holdout: v2 vs v3 (materials) ---
holdout = pd.read_csv(OUT_DIR / "weak_train.csv", dtype=str)
holdout = holdout[holdout["split"] == "holdout"]
examples = []
for row in train.itertuples(index=False):
    if row.id not in set(holdout["id"]):
        continue
    m2 = set(gaz.extract(row.title, row.description, strict=True, canonical=False)["materials"])
    m3 = set(gaz.extract(row.title, row.description, strict=True, canonical=True)["materials"])
    if m2 != m3:
        examples.append(
            {
                "id": row.id,
                "title": (row.title or "")[:70],
                "materials_v2": sorted(m2),
                "materials_v3": sorted(m3),
            }
        )
    if len(examples) >= 5:
        break
print("\\nПримеры holdout: materials v2 ≠ v3 (первые 5):")
display(pd.DataFrame(examples))

# --- C2) пример «на коже» ---
skin = train.loc[
    (train["title"].fillna("") + " " + train["description"].fillna(""))
    .str.lower()
    .str.contains("на коже", regex=False)
].head(1)
if len(skin):
    r = skin.iloc[0]
    print("\\nПример id", r["id"], "| фраза «на коже»:")
    print("  title:", r["title"][:100])
    print("  v2 materials:", gaz.extract(r["title"], r["description"], strict=True, canonical=False)["materials"])
    print("  v3 materials:", gaz.extract(r["title"], r["description"], strict=True, canonical=True)["materials"])

# --- D) test: предсказания submission v2 (эталона нет) ---
submit = pd.read_csv(SUBMIT_PATH, dtype=str)
merged = test.merge(submit, on="id", suffixes=("_raw", ""))
qual = []
for slot in SLOTS:
    nonempty = merged[merged[slot].map(lambda x: x != "[]")]
    if len(nonempty):
        r = nonempty.iloc[0]
        qual.append(
            {
                "id": r["id"],
                "слот": slot,
                "pred": r[slot],
                "title": r["title"][:80],
                "заметка": "gold на test скрыт; иллюстрация формата сабмита",
            }
        )
print("\\nTest: по одному примеру непустого слота (submission v2):")
display(pd.DataFrame(qual))
'''
        )
    )

    cells.append(
        md(
            """
**Вывод: интерпретация (критерий 3).**

Цифры FP/FN — **таблица в code-ячейке §10b** (берёт `per_slot` из **`HOLDOUT_MODEL_ROWS`**, заполняется в §10). Без GPU там будет пояснение, что нужен прогон §10 с обучением. Качественные примеры — в той же ячейке.
"""
        )
    )

    cells.append(
        md(
            """
## Итог: EDA + выбор модели для сдачи

1. **EDA (§1–7):** утечек нет; сдвиг train→test по size/length (§3); риск-контексты (§5); `weak_train` = gazetteer v2.
2. **Сабмит:** §9 — таблица на test, `baseline_submission.csv` (v1), `submission.csv` (v2), скрин лидерборда.
3. **Модели (§10, GPU):** CRF, BiLSTM-CRF, LinearSVC vs учитель на holdout; сабмит остаётся gazetteer v2.
4. **Интерпретация (§10b):** FP/FN по слотам, примеры id.
5. **Сдача:** Kaggle Notebooks → Submit из **`/kaggle/working/submission.csv`**.
"""
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    if legacy.exists():
        legacy.unlink()
    print("wrote", out, "cells", len(cells))


if __name__ == "__main__":
    main()