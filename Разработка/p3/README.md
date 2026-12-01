# Project 3 — IR / ранжирование (задание 3)

| Файл | Назначение |
|------|------------|
| [Playbook_p3_IR.md](./Playbook_p3_IR.md) | Пошаговая реализация для агента |
| `ТЗ_трансформеры_3.md` | Постановка, данные, сдача |
| `Критерии_оценки_трансформеры_3.txt` | Баллы курса |
| `Arch_TechDesign_ProductRanking.txt` | Техдизайн: retrieval → rerank → top-10 |

**Данные:** положить в `Разработка/p3/data/` или в `project3/data/` после появления каталога `project3/` — `catalog.csv`, `train.csv`, `test.csv`, `sample_submission.csv`.

**Общие правила монорепозитория:** [Playbook_реализация_агентом.md](../Playbook_реализация_агентом.md).

**Соревнование:** [mephi-nlp-ir-task](https://www.kaggle.com/competitions/mephi-nlp-ir-task) · метрика **NDCG@10**.

---

```
Проект: MEPhI — задание 3 (project3, IR).

Инструкции:
- Разработка/p3/Playbook_p3_IR.md
- Разработка/Playbook_реализация_агентом.md
- Разработка/p3/ТЗ_трансформеры_3.md, Критерии_оценки_трансформеры_3.txt
- Эталон структуры: project1/, project2/ → скелет project3/ по Playbook §2

DoD: validate submission (137×10 id из catalog), BM25 baseline + финальный метод, Kaggle Notebook Run All, скрин LB.

Сейчас: проверь data/, validate_submission, run_bm25_baseline → первый CSV. Без cross-encoder до стабильного baseline.
```