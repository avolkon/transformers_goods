"""avo_IR8 → avo_IR9: не переустанавливать numpy, печатать полный путь CSV."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "avo_IR8.ipynb"
DST = ROOT / "notebooks" / "avo_IR9.ipynb"

OLD_CELL = '''# @title Зависимости с закреплёнными версиями
"""numpy ставим до импорта: от его версии зависит top-10 при равных BM25-скорах."""
import importlib.metadata as importlib_metadata
import subprocess
import sys

# numpy 2.4.4 — тот же argpartition, что у файла с public 0.62835.
# В numpy 2.1.3 при равных скорах top-10 другой, public падает до 0.62579.
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "numpy==2.4.4",
        "rank-bm25==0.2.2",
        "pymorphy3==2.0.6",
    ]
)
'''

NEW_CELL = '''# @title Зависимости с закреплёнными версиями
"""numpy на Kaggle уже загружен. Повторная установка обрывает ядро
до записи baseline_submission.csv и submission.csv, и Output пустой.
rank-bm25 и pymorphy3 ставим только если их нет."""
import importlib
import importlib.metadata as importlib_metadata
import subprocess
import sys

for spec, mod in (
    ("rank-bm25==0.2.2", "rank_bm25"),
    ("pymorphy3==2.0.6", "pymorphy3"),
):
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", spec, "-q"]
        )
'''

OLD_BASE = '''print(
    "baseline_submission.csv строк=%d sha256=%s"
    % (len(reload_b), file_sha256(BASELINE_PATH))
)
'''

NEW_BASE = '''print(
    "baseline_submission.csv строк=%d sha256=%s"
    % (len(reload_b), file_sha256(BASELINE_PATH))
)
print("baseline path:", BASELINE_PATH.resolve())
'''

OLD_SUB = '''print("submission.csv строк=%d" % len(reload_sub))
print("sha256=%s" % sha)
print("совпал с файлом public 0.65365:", sha == EXPECTED_SHA256)
'''

NEW_SUB = '''print("submission.csv строк=%d" % len(reload_sub))
print("sha256=%s" % sha)
print("совпал с файлом public 0.65365:", sha == EXPECTED_SHA256)
print("submit path:", SUBMIT_PATH.resolve())
'''


def as_text(source) -> str:
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def to_source(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    return [ln + "\n" for ln in text.split("\n")[:-1]]


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    n_cell = n_base = n_sub = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = as_text(cell.get("source", ""))
        new = text
        if OLD_CELL in new:
            new = new.replace(OLD_CELL, NEW_CELL)
            n_cell += 1
        if OLD_BASE in new:
            new = new.replace(OLD_BASE, NEW_BASE)
            n_base += 1
        if OLD_SUB in new:
            new = new.replace(OLD_SUB, NEW_SUB)
            n_sub += 1
        if new != text:
            cell["source"] = to_source(new)
    if (n_cell, n_base, n_sub) != (1, 1, 1):
        raise SystemExit("edits cell=%s base=%s sub=%s" % (n_cell, n_base, n_sub))
    if "numpy==2.4.4" in "".join(
        as_text(c.get("source", "")) for c in nb["cells"] if c["cell_type"] == "code"
    ):
        raise SystemExit("numpy pin still present")
    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", DST, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
