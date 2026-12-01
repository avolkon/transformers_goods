"""Put LB screenshot into avo_IR.ipynb as a simple markdown image."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb_path = ROOT / "notebooks" / "avo_IR.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))

nb["cells"] = [
    c
    for c in nb["cells"]
    if "# @title §8b. Скрин Public Leaderboard" not in "".join(c.get("source", []))
]

new_md = [
    "## §8. Сдача и Public Leaderboard\n",
    "\n",
    "| Файл | Что это |\n",
    "|------|---------|\n",
    "| `baseline_submission.csv` | §4 BM25, 137×10, id из catalog |\n",
    "| `submission.csv` | §6 BM25F, тот же контракт, **файл отправки** |\n",
    "\n",
    "**Public NDCG@10 = 0.62835**, место **9** (01.12.2026).\n",
    "\n",
    "![Public Leaderboard](lb_public.png)\n",
]

for cell in nb["cells"]:
    if "## §8. Сдача и Public Leaderboard" in "".join(cell.get("source", [])):
        cell["source"] = new_md
        break

nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", nb_path)
