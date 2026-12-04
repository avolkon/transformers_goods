# Пошаговая реализация project2 (NER атрибутов товара)

**Задание:** MEPhI / Практикум — ДЗ №2, соревнование [Product Attribute NER](https://www.kaggle.com/competitions/mephi-product-attribute-ner).

**Метрика Kaggle:** exact-match по четырём слотам (`colors`, `materials`, `length`, `size`) в одной строке. **Метрика курса (ноутбук):** EDA, сравнение моделей, P/R/F1 по типам атрибутов, разбор ошибок — см. `ТЗ2_NER_goods_RU`.

**Общие принципы репозитория, коммитов и «код vs ноутбук»:** `Разработка/Playbook_реализация_агентом.md` (для p1). Ниже — **только NER**, без TF-IDF, `subject` и FIT по unique text.

**Связанные файлы:** `ТЗ2_NER_goods_RU`, `Чеклист_до_первого_csv.md`, `План_p2_NER.md`, `EDA_и_выбор_модели.md`, `Лидерборд_public.md`, `Arch_TechDesign_ProductSubject.txt` — **не** для p2 (это p1).

---

## 0. Первый шаг после получения ТЗ

**До любого кода:**

1. Прочитать **ТЗ** (`ТЗ2_NER_goods_RU`) и **Rules** Kaggle: запрет LLM на test, Naitii, внешних меток; лимит сабмитов; два финала.
2. Сверить **данные:** train 22654, test **400**, sample 400; колонки `id,title,description` и `id,colors,materials,length,size`; ячейки сабмита — **JSON-списки строк** из `vocabs.json`.
3. Зафиксировать **Definition of Done** (из `План_p2_NER.md`):
   - `baseline_submission.csv` — loose gazetteer (example);
   - `submission.csv` — финальный сабмит;
   - ноутбук **Save & Run All** на Kaggle без ручных правок и без `git clone`;
   - скрин public leaderboard в ноутбуке и в `Разработка/p2/`.
4. Проверить локально `project2/data/`: файлы на месте, **пересечение `id` train∩test = 0**, ключи и размеры `vocabs.json`.
5. Набросать техдизайн: **gazetteer → weak labels → CRF / теггер**; encoder — только при GPU и явном решении.

**Первый артефакт агента:** чеклист разрешено/запрещено + этапы до первого CSV (см. `Чеклист_до_первого_csv.md`), не BiLSTM.

---

## 1. Как вести разработку

| Принцип | Практика p2 |
|--------|-------------|
| Воспроизводимость | `RANDOM_STATE = 42` в коде и `meta.json`; pin pip в §0 ноутбука (`sklearn-crfsuite==0.3.6`) |
| Код vs ноутбук | **Эталон:** `src/product_ner/` + `scripts/`; **сдача:** self-contained `notebooks/avo_NER.ipynb` (логика gazetteer/CRF продублирована в ячейках для Kaggle) |
| Два контура | **Офлайн:** holdout 20% weak_train (4535), exact-match / F1 по слотам; **онлайн:** public LB (exact-match на 400) |
| Не путать метрики | Holdout с **gold = gazetteer v2** → gazetteer даёт 1.0 на holdout; learned-модели сравнивают «насколько повторяют учителя», не «истину Kaggle» |
| Слабые метки | Единый учитель для обучения и сравнения: **gazetteer strict v2** (`strict=True`, `canonical=False`), согласованный с финальным `submission.csv` |
| Сабмиты | `submissions/<experiment>/` + `submission.csv` + `meta.json`; дубли в корне (`submission_v2.csv`) — для удобства, канон в `submissions/` |
| Документация | Markdown-вывод **после каждого блока EDA/моделей**, не один абзац в конце |
| Порядок | **Данные → baseline CSV → EDA → strict v2 + weak_train → сравнение моделей → финал → ноутбук Run All → LB** |

---

## 2. Структура `project2/`

```
project2/
├── data/                    # train, test, sample_submission, vocabs, weak_train (генерируется)
├── src/product_ner/         # gazetteer, text, data, submission, token_ner, bilstm_crf, …
├── scripts/
│   ├── run_baseline.py      # gazetteer v1/v2/v3/v4 → submissions/
│   ├── run_eda.py           # графики → notebooks/eda/
│   ├── run_token_tune.py    # LinearSVC-теггер
│   ├── run_ner_compare.py   # holdout: gazetteer vs CRF vs BiLSTM vs SVC
│   ├── _build_avo_NER_eda.py  # сборка avo_NER.ipynb
│   └── _annotate_gazetteer_ru.py  # комментарии в patch §2b
├── notebooks/
│   ├── avo_NER.ipynb        # полный сдаваемый ноутбук (EDA §1–7, §8–10, отчёт)
│   ├── avo_NER_eda.ipynb    # облегчённый EDA-only (критерий 1)
│   ├── patch_colab/         # источник ячейки §2b для сборки
│   └── eda/                 # png + summary.json (скрипт run_eda)
├── submissions/             # baseline, gazetteer_v2/v3/v4, token_tune, …
├── tests/                   # validate_submission, gazetteer rules
└── pyproject.toml
```

**Агент создаёт скелет до обучения:** как в `Чеклист_до_первого_csv.md` (шаги 3–6), без CRF и без ноутбука до первого локального CSV.

---

## 3. Какой результат получить первым

**Цель этапа 1:** замкнутый контур **словаря**, не лучший LB.

1. `normalize_text` — lower, `ё→е`, схлопывание пробелов (`text.py`).
2. `Gazetteer(vocabs)` — longest match по `title` + `description`, слоты → списки канонов, `[]` если пусто.
3. `slots_to_json` → колонки CSV как JSON-строки.
4. `validate_submission(submission, test, vocabs)` — колонки, 400 строк, уникальные `id`, множество `id` = test, JSON-списки, значения ∈ vocab.
5. `python project2/scripts/run_baseline.py` → `submissions/baseline/baseline_submission.csv` + `meta.json`.
6. Один сабмит → public score в `Лидерборд_public.md` (ориентир v1 ≈ 0.483).

**Стоп** после локальной проверки (шаг 8 чеклиста). EDA-ноутбук и модели 2–4 — только после «да» на сводку.

---

## 4. EDA (критерий «комплексный анализ»)

Мультимодальный текст: **`title` + `description`**, четыре **закрытых слота**. В `avo_NER.ipynb` — отдельные code-ячейки §1–§7 и markdown-выводы между ними.

| Блок | Что сделать | Зачем |
|------|-------------|--------|
| Аудит | схема, dtype, `id` train∩test, дубли title | утечки, масштаб |
| Пропуски | пустой `description` (train ~724) | слоты часто только в title |
| Длина | median / p95 / p99, хвост без обрезки | размер/состав в конце описания |
| Слабые метки | fill-rate по слотам train vs test | сдвиг test (size/length) |
| Корреляции | Pearson по бинарному presence слотов | не «матрица признаков», а связь слотов |
| Риск-контексты §5 | «на коже», сетка, см, outfit, … | обоснование **strict / canonical** |
| Предобработка §6 | что нормализуем, что не режем | контракт gazetteer |
| weak_train §7 | 22 654 строк, holdout 4535 | учитель v2 для §10 |

**Графики offline:** `python project2/scripts/run_eda.py` → `notebooks/eda/*.png`, `summary.json`.

**Вывод EDA:** exact-match жёсткий; ложные материалы/размеры в маркетинговом тексте режутся правилами gazetteer, не «ещё одной моделью».

---

## 5. Словарь: режимы и сабмиты (модель A)

| Режим | Флаги | Роль |
|-------|--------|------|
| v1 baseline | loose | `baseline_submission.csv` (ТЗ) |
| v2 финал | `strict=True`, `canonical=False` | **`submission.csv`**, weak_train, учитель §10 |
| v3 | `canonical=True` | меньше FP «Кожа» на train, другой fill на test |
| v4 | `material_scope=True` | материал только title / состав |

Сравнение на **test (400):** таблица fill и `строк≠v2` в §9 ноутбука. Public LB — только из скрина после Submit, не константы в коде.

**Инвариант Run All:** в ячейке gazetteer должны быть определены все хелперы (`slots_to_json`, `_fix_leather`, …) — §0b + полный хвост §2b (см. патч-скрипты в `scripts/_patch_*`).

---

## 6. Модели B–D (критерий 2 Практикума)

Минимум **два разных подхода** + метрики по слотам. В репозитории:

| № | Подход | Где |
|---|--------|-----|
| 1 | Gazetteer | `gazetteer.py`, §2b–§9 ноутбука |
| 2 | sklearn-CRF | §8b/§10, `token_ner.py`, `run_ner_compare.py` |
| 3 | LinearSVC по токенам | §10, `run_token_tune.py` |
| 4 | BiLSTM-CRF | §8b/§10, `bilstm_crf.py` (GPU) |

**Сравнение на одних данных:**

- Holdout **4535** из `weak_train.csv`, seed 42.
- Таблица: exact-match строки, macro-F1, per-slot P/R/F1 (`HOLDOUT_MODEL_ROWS` в §10, без внешних json).
- §10b — качественные примеры и пер-AGR ошибок (критерий 3).

**Финальный сабмит Kaggle остаётся gazetteer v2**, если LB и согласованность с weak_train важнее holdout learned-моделей (зафиксировать в markdown §6 ноутбука).

Тюнинг CRF/SVC — сетка в §10 или в `scripts/`, лог в `submissions/token_tune/report.json`. Одна ось за раз.

**Encoder (ruBERT):** только при GPU и времени; иначе явный отказ в отчёте. Не сабмитить модель с нулевым LB.

---

## 7. Обоснование финального решения

1. **Постановка:** закрытые словари, exact-match, короткий русский e-commerce текст.
2. **Ограничение:** нет gold train → weak labels = gazetteer; CRF учится повторять учителя.
3. **Офлайн:** таблица §10; типично LinearSVC/CRF близки к учителю; size — главный источник расхождений.
4. **Онлайн:** v2 лучше v1/v3/v4 на public (см. `Лидерборд_public.md`).
5. **Риски §5:** «на коже» — v2 vs v3; контекстные фильтры в коде gazetteer.
6. **Решение:** example = v1, финал = **v2**; learned-модели — для критерия 2, не для замены сабмита без отдельного обоснования.

Факты — из ячеек ноутбука и LB; гипотезы — помечать до прогона.

---

## 8. Сборка ноутбука (Kaggle Notebooks)

**Сдаваемый файл:** `project2/notebooks/avo_NER.ipynb`.

**Kaggle:** Internet On, GPU для §10; данные competition input; **working:** `baseline_submission.csv`, `submission.csv`; только `%pip`, без `git+https`.

| § | Содержание | Критерий |
|---|------------|----------|
| 0 | Импорты, pin pip, `SLOTS`, `RANDOM_STATE` | код |
| 0b | Хелперы gazetteer (`slots_to_json`, …) | Run All |
| 1 | Пути, загрузка train/test/vocabs | EDA |
| 2b | `Gazetteer`, `normalize_text` | код |
| 3–7 | EDA, weak_train, выводы markdown | 1 |
| 8a–8b | token NER, BiLSTM-CRF (в ноутбуке) | 2 |
| 9 | v1–v4, `validate_submission`, финальные CSV | Rules |
| 10 | Holdout: gazetteer, CRF, BiLSTM, LinearSVC | 2 |
| 10b | Ошибки по слотам, примеры | 3 |
| финал | Итог, приложения, **скрин LB** | Rules §8 |

**Сборка из репозитория:** `python project2/scripts/_build_avo_NER_eda.py` (перезаписывает ipynb — бэкапить ручные правки).

**Проверка перед сдачей:** Save Version → **Save & Run All**; без `NameError`; оба CSV в output; `validate_submission` без исключений.

**Упрощённый EDA:** `avo_NER_eda.ipynb` — только критерий 1, без §8–10.

---

## 9. Аналитические заметки в ноутбуке

1. **Загрузка** — размеры, vocab, утечки по `id`.
2. **Gazetteer** — роль в пайплайне, strict vs canonical.
3. **Распределения / weak** — fill, корреляции слотов.
4. **Длина / риски** — почему не режем текст; таблица контекстов.
5. **weak_train** — согласованность с финальным v2.
6. **Сабмиты §9** — таблица на test, выбор `FINAL_MODE`.
7. **Модели §10** — holdout, без заранее прошитых LB-констант.
8. **§10b** — FP/FN по слотам, кейс «на коже».
9. **Сдача** — оба CSV, скрин LB.

**Тон:** как в Playbook p1 — разделять прогноз и результат прогона.

---

## 10. Чеклист агента (project2)

- [ ] `ТЗ2_NER_goods_RU`, Rules, DoD записаны (`План_p2_NER.md`)
- [ ] `project2/data/` проверены; тесты `test_data`, `test_gazetteer`
- [ ] `run_baseline.py` → baseline CSV + meta; сабмит v1; score в `Лидерборд_public.md`
- [ ] gazetteer v2 → `submission_v2` / `submissions/gazetteer_v2/`
- [ ] EDA: ноутбук §3–7 или `run_eda.py` + выводы
- [ ] `weak_train.csv` (strict v2, holdout 4535)
- [ ] ≥2 learned-модели, таблица holdout, §10b
- [ ] `avo_NER.ipynb` Run All на Kaggle
- [ ] Скрин LB в ноутбуке и `Разработка/p2/`
- [ ] Git: коммиты по смыслу; без секретов; веса не в git

---

## 11. Типичные ошибки агента

| Проблема | Что делать |
|----------|------------|
| `NameError: slots_to_json` после Restart | §0b + полный §2b; не полагаться на kernel с прошлого запуска |
| Два полных `extract(..., canonical=True)` на 22k | §5: `materials_v3_from_v2` после одного strict extract |
| Holdout gazetteer v2 = 1.0 | Ожидаемо; gold = учитель |
| Дубли CSV по всему дереву | Канон в `submissions/`; чистка по согласованию с пользователем |
| Пересборка `_build_avo_NER_eda.py` без бэкапа | Стирает Colab-outputs и ручной markdown |
| Сабмит learned-модели без LB-выигрыша | Финал остаётся v2, модели — в отчёте |

---

*Версия playbook: синхронизировано с репозиторием `feat/p2-attribute-ner`, ноутбуки `avo_NER.ipynb`, `avo_NER_eda.ipynb`, декабрь 2026.*