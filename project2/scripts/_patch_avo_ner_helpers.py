"""One-off patch: §0b gazetteer helpers, pip pin, validate_submission in avo_NER.ipynb."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "avo_NER.ipynb"
    patch_path = root / "notebooks" / "patch_colab" / "02b_gazetteer_cell_ru.py"
    patch_text = patch_path.read_text(encoding="utf-8")
    idx = patch_text.index("def _letter_has_size_context")
    helpers_src = patch_text[idx:].strip()

    preamble = '''# @title §0b. Вспомогательные функции gazetteer (strict / canonical)
"""Хелперы из product_ner/gazetteer.py — нужны для §2b Gazetteer и сабмита.
Требуют _LETTER_CONTEXT и _GRID_SETKA (дублируют §2b для порядка Run All)."""

# Контекст буквы-размера и отличие размерной сетки от материала «Сетка»
_LETTER_CONTEXT = re.compile(r"(?:размер\\w*|sizes|size|[-–—/(,:])\\s*$", re.IGNORECASE)
_GRID_SETKA = re.compile(r"(?:размерн\\w*|широк\\w*)\\s+$", re.IGNORECASE)

'''
    full_src = preamble + helpers_src

    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    if any("§0b. Вспомогательные функции gazetteer" in "".join(c.get("source", [])) for c in nb["cells"]):
        print("§0b already present, skipping insert")
    else:
        new_cell = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"id": "gazetteer-helpers-0b"},
            "outputs": [],
            "source": [line + "\n" for line in full_src.split("\n")],
        }
        nb["cells"].insert(2, new_cell)
        print("inserted §0b at index 2")

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell.get("source", []))
        if "%pip install" in src and "§0" in src:
            cell["source"] = [
                ln.replace(
                    "%pip install -q sklearn-crfsuite seqeval",
                    '%pip install -q "sklearn-crfsuite==0.3.6"',
                ).replace(
                    '%pip install -q "sklearn-crfsuite==0.3.6" seqeval',
                    '%pip install -q "sklearn-crfsuite==0.3.6"',
                )
                for ln in cell["source"]
            ]
            break

    validate_old = """def validate_submission(submission: pd.DataFrame, test_df: pd.DataFrame, vocabs: dict) -> None:
    # формат сабмита жёсткий: id + 4 слота, порядок колонок фиксирован
    cols = [\"id\", *SLOTS]
    if list(submission.columns) != cols:
        raise ValueError(submission.columns)
    if len(submission) != len(test_df):
        raise ValueError(\"row count\")
    # значения вне словаря — прямое нарушение формата задачи, падаем сразу
    for slot in SLOTS:
        allowed = set(vocabs[slot])
        for raw in submission[slot]:
            items = json.loads(raw)
            if any(x not in allowed for x in items):
                raise ValueError(f\"unknown in {slot}\")"""

    validate_new = """def parse_slot_cell(value: object) -> list[str]:
    try:
        items = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f\"slot cell is not JSON: {value!r}\") from exc
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError(f\"slot cell must be a JSON list of strings: {value!r}\")
    return items


def validate_submission(submission: pd.DataFrame, test_df: pd.DataFrame, vocabs: dict) -> None:
    cols = [\"id\", *SLOTS]
    if list(submission.columns) != cols:
        raise ValueError(f\"columns must be {cols}; got {list(submission.columns)}\")
    if len(submission) != len(test_df):
        raise ValueError(f\"row count {len(submission)} != test {len(test_df)}\")
    if submission[\"id\"].duplicated().any():
        raise ValueError(\"submission has duplicate ids\")
    if set(submission[\"id\"]) != set(test_df[\"id\"]):
        raise ValueError(\"submission ids must match test ids\")
    for slot in SLOTS:
        allowed = set(vocabs[slot])
        for raw in submission[slot]:
            items = parse_slot_cell(raw)
            if len(items) != len(set(items)):
                raise ValueError(f\"duplicate values in {slot}: {items}\")
            unknown = [x for x in items if x not in allowed]
            if unknown:
                raise ValueError(f\"{slot} values not in vocab: {unknown[:5]}\")"""

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell.get("source", []))
        if "def validate_submission(submission: pd.DataFrame" in src and "§9." in src:
            new_src = src.replace(validate_old, validate_new)
            if new_src == src and "parse_slot_cell" not in src:
                raise RuntimeError("validate_submission block not found for replace")
            cell["source"] = [line + "\n" for line in new_src.split("\n")]
            print("updated validate_submission in §9")
            break

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", nb_path)


if __name__ == "__main__":
    main()