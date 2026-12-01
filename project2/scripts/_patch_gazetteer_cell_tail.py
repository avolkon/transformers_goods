"""Append missing gazetteer helpers to §2b cell if truncated."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "avo_NER.ipynb"
    patch_path = root / "notebooks" / "patch_colab" / "02b_gazetteer_cell_ru.py"
    patch_text = patch_path.read_text(encoding="utf-8")
    idx = patch_text.index("def _letter_has_size_context")
    tail = patch_text[idx:].strip()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell.get("source", []))
        if "class Gazetteer" not in src or "def _material_span_ok" not in src:
            continue
        if "def slots_to_json" in src:
            print("§2b already has slots_to_json")
            return
        if not src.rstrip().endswith("return False"):
            # still append before last newline if ends with _material_span_ok block
            pass
        src = src.rstrip() + "\n\n" + tail + "\n"
        cell["source"] = [line + "\n" for line in src.split("\n")]
        nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
        print("appended helpers tail to §2b gazetteer cell")
        return
    raise RuntimeError("gazetteer cell not found")


if __name__ == "__main__":
    main()