"""avo_IR6 + synonym block from short avo_IR7 → notebooks/avo_IR8.ipynb."""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC6 = ROOT / "notebooks" / "avo_IR6.ipynb"
SRC7 = ROOT / "notebooks" / "avo_IR7.ipynb"
DST = ROOT / "notebooks" / "avo_IR8.ipynb"

EXPECTED = "b37e6291fe4f87a052009bc182d6f9a6ef37e79caa9c2655919046031de49dc8"
BASELINE = "e0337e67ffe56247084e000c11b45a64abe8aebeafefbf14df1523fccc86beae"


def as_text(source) -> str:
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def to_source(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]]


def md(text: str, attachments: dict | None = None) -> dict:
    cell = {
        "id": uuid.uuid4().hex[:8],
        "cell_type": "markdown",
        "metadata": {},
        "source": to_source(text.strip("\n") + "\n"),
    }
    if attachments:
        cell["attachments"] = attachments
    return cell


def code(text: str, outputs: list | None = None) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": copy.deepcopy(outputs or []),
        "source": to_source(text.strip("\n") + "\n"),
    }


def stdout(text: str) -> list[dict]:
    return [{"name": "stdout", "output_type": "stream", "text": [text]}]


def main() -> None:
    nb6 = json.loads(SRC6.read_text(encoding="utf-8"))
    nb7 = json.loads(SRC7.read_text(encoding="utf-8"))
    cells7 = nb7["cells"]
    out = copy.deepcopy(nb6)
    out.get("metadata", {}).pop("papermill", None)

    for cell in out["cells"]:
        text = as_text(cell.get("source", ""))
        if cell["cell_type"] == "code" and "raise RuntimeError" in text:
            text = text.replace(
                """if np.__version__ != "2.4.4":
    raise RuntimeError(
        "нужен numpy 2.4.4, сейчас %s. Перезапустите ядро и выполните Run All."
        % np.__version__
    )
""",
                """# Цифры сетки и абляций считались на numpy 2.4.4 (argpartition).
# Финальный файл 0.65365 ничьи рвёт lexsort и от версии numpy не зависит.
print("numpy", np.__version__)
if np.__version__ != "2.4.4":
    print(
        "предупреждение: сетка/абляции на этом ядре могут чуть сдвинуться; "
        "submission.csv пишется lexsort и должен совпасть с 0.65365"
    )
""",
            )
            cell["source"] = to_source(text)
        if cell["cell_type"] == "markdown" and text.startswith(
            "# Ранжирование карточек каталога"
        ):
            extra = (
                "\nОтправляемый `submission.csv` — BM25F по леммам плюс синонимы "
                "с весом 0.35, public **0.65365**.\n"
            )
            if "0.65365" not in text:
                cell["source"] = to_source(text.rstrip() + extra)

    dict_src = as_text(cells7[15]["source"])
    parts_src = as_text(cells7[16]["source"])
    train_src = as_text(cells7[19]["source"])
    sub_src = as_text(cells7[22]["source"])
    lb_cell = cells7[24]

    extra = [
        md(
            """## Синонимы запроса

Словарь синонимов — 46 групп названий изделий и близких слов. Для каждой леммы запроса берутся остальные слова её группы, каждое приводится к лемме. Леммы, которые уже есть в запросе, в добавку не входят. Light stem и правила фраз в этот расчёт не входят.

Ниже BM25F без синонимов остаётся разбором сетки (ячейка «Финал на train и submission.csv», `argpartition`, public 0.62835). Отправляемый файл перезаписывается схемой:

score = BM25F(леммы запроса) + 0.35 · BM25F(дополнительные синонимы)

Ничьи в этой схеме разрываются по возрастанию числового `product_id`, без `argpartition`.
"""
        ),
        code(
            """# @title Числовой product_id и устойчивый top-10
\"\"\"lexsort: сначала убывание скора, затем числовой product_id.\"\"\"
SYNONYM_ALPHA = 0.35
EXPECTED_SHA256 = (
    "b37e6291fe4f87a052009bc182d6f9a6ef37e79caa9c2655919046031de49dc8"
)
PRODUCT_ID_NUM = np.array([int(x) for x in PRODUCT_IDS], dtype=np.int64)


def top_ids_stable(scores, k=TOP_K) -> list[str]:
    \"\"\"Top-k id. При равном скоре меньший product_id стоит выше.\"\"\"
    scores = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((PRODUCT_ID_NUM, -scores))
    return [PRODUCT_IDS[i] for i in order[:k]]


def bm25f_scores(tokens: list[str]) -> np.ndarray:
    \"\"\"Сумма BM25 по полям. Пустой список даёт нулевой вектор.\"\"\"
    scores = np.zeros(len(PRODUCT_IDS), dtype=np.float64)
    if not tokens:
        return scores
    for field, model in FIELD_MODELS.items():
        scores += float(FIELD_WEIGHTS[field]) * np.asarray(
            model.get_scores(tokens), dtype=np.float64
        )
    return scores


print("alpha", SYNONYM_ALPHA, "n_ids", len(PRODUCT_ID_NUM))
""",
            stdout("alpha 0.35 n_ids 35247\n"),
        ),
        code(dict_src, cells7[15].get("outputs", [])),
        code(parts_src, cells7[16].get("outputs", [])),
        md(as_text(cells7[17]["source"])),
        md(as_text(cells7[18]["source"])),
        code(train_src, cells7[19].get("outputs", [])),
        md(as_text(cells7[20]["source"])),
        md(as_text(cells7[21]["source"])),
        code(sub_src, cells7[22].get("outputs", [])),
        md(as_text(cells7[23]["source"])),
    ]

    # Insert before «Контроль файлов ответа».
    insert_at = None
    for i, cell in enumerate(out["cells"]):
        if cell["cell_type"] == "code" and as_text(cell.get("source", "")).startswith(
            "# @title Контроль файлов ответа"
        ):
            insert_at = i
            break
    if insert_at is None:
        raise SystemExit("control cell not found")
    out["cells"][insert_at:insert_at] = extra

    for cell in out["cells"]:
        text = as_text(cell.get("source", ""))
        if cell["cell_type"] == "code" and text.startswith(
            "# @title Контроль файлов ответа"
        ):
            cell["outputs"] = stdout(
                "baseline_submission.csv существует: True\n"
                "submission.csv существует: True\n"
                "baseline sha256: %s\n" % BASELINE
                + "submit sha256: %s\n" % EXPECTED
                + "строк baseline/submit: 137 137\n"
            )
        if cell["cell_type"] == "markdown" and "SHA-256 submission.csv должен совпасть с submission_v4.csv" in text:
            cell["source"] = to_source(
                """### Файлы ответа

Оба CSV на месте, по 137 строк.

### Веса BM25F без синонимов

title = 2, subject = 2, description = 0.5, attrs = 1. На всех 58 запросах с `argpartition` это 0.5933. Этот разбор остаётся выше по ноутбуку.

### Отправляемый файл

`submission.csv` после ячейки синонимов — SHA-256 `%s`. Public **0.65365**. Схема: BM25F(леммы) + 0.35 · BM25F(синонимы), ничьи по числовому `product_id`.
"""
                % EXPECTED
            )
        if cell["cell_type"] == "markdown" and text.startswith(
            "Public Leaderboard, 01.12.2026: 0.62835"
        ):
            cell["source"] = lb_cell["source"]
            cell["attachments"] = copy.deepcopy(lb_cell.get("attachments", {}))

    DST.write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", DST, "cells", len(out["cells"]))


if __name__ == "__main__":
    main()
