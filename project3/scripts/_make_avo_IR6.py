"""avo_IR5.ipynb → avo_IR6.ipynb: pin numpy 2.4.4 so top-10 matches submission_v4."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "notebooks" / "avo_IR5.ipynb"
dst = ROOT / "notebooks" / "avo_IR6.ipynb"

OLD_PIN = """PINNED = (
    ("rank-bm25==0.2.2", "rank_bm25"),
    ("pymorphy3==2.0.6", "pymorphy3"),
)
for spec, mod in PINNED:
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", spec, "-q"]
        )"""

NEW_PIN = """# numpy 2.4.4 — тот же argpartition, что у файла с public 0.62835.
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
)"""

OLD_DOC = "Ставим только то, чего нет в ядре. pandas/numpy не трогаем — на Kaggle они уже есть."
NEW_DOC = "numpy ставим до импорта: от его версии зависит top-10 при равных BM25-скорах."

OLD_MD = "Top-10 как в avo_IR1: argpartition, затем argsort по -score."
NEW_MD = (
    "Top-10 как в avo_IR1. Для этого в ядре numpy 2.4.4: "
    "в 2.1.3 argpartition при ничьих берёт другие id."
)


def as_text(source) -> str:
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def to_source(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]]


def main() -> None:
    nb = json.loads(src.read_text(encoding="utf-8"))
    nb.get("metadata", {}).pop("papermill", None)
    n_pin = n_check = n_md = 0
    for cell in nb["cells"]:
        text = as_text(cell.get("source", ""))
        if cell["cell_type"] != "code":
            if OLD_MD in text:
                cell["source"] = to_source(text.replace(OLD_MD, NEW_MD))
                n_md += 1
            continue
        new = text
        if OLD_PIN in new:
            new = new.replace(OLD_PIN, NEW_PIN).replace(OLD_DOC, NEW_DOC)
            new = new.replace("import importlib\n", "", 1)
            n_pin += 1
        if (
            "import numpy as np\n" in new
            and "np.__version__" not in new
            and "RANDOM_STATE = 42" in new
        ):
            new = new.replace(
                "import numpy as np\n",
                "import numpy as np\n"
                "\n"
                "if np.__version__ != \"2.4.4\":\n"
                "    raise RuntimeError(\n"
                "        \"нужен numpy 2.4.4, сейчас %s. Перезапустите ядро и выполните Run All.\"\n"
                "        % np.__version__\n"
                "    )\n",
            )
            n_check += 1
        if new != text:
            cell["source"] = to_source(new)
    if n_pin != 1 or n_check != 1 or n_md != 1:
        raise SystemExit("unexpected edits pin=%s check=%s md=%s" % (n_pin, n_check, n_md))
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
