# Public Leaderboard — mephi-nlp-ir-task

Порог **топ-5** (public, 2026-12-01): **0.66101**. Всего команд на скрине: ≥26.

| Дата | Эксперимент | Public NDCG@10 | Место | Примечание |
|------|-------------|----------------|-------|------------|
| 2026-12-01 | `bm25` v1 (`submission_v1.csv`) | **0.39746** | 26 | Train-all NDCG@10 = 0.4126; см. `submissions/bm25/diagnosis.json` |
| 2026-12-01 | `bm25_title3` v2 (`submission_v2.csv`) | **0.44752** | предпоследнее | title×3; train-all NDCG@10 = 0.4673 (+0.05 к v1, как на train) |
| 2026-12-01 | `hybrid_e5s` v3 (`submission_v3.csv`) | не отправляли | — | CV хуже BM25F |
| 2026-12-01 | `bm25f_cvbest` v4 (`submission_v4.csv`) | **0.62835** | **9** | CV NDCG@10 0.593 ± 0.108; train-all 0.593 |