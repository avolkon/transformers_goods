"""Generate §2b code cell with Russian docstrings for copy-paste."""
from __future__ import annotations

import re
from pathlib import Path

DOC: dict[str, str] = {
    "_color_pattern": "Regex для канонического цвета: особые слова, окончания прилагательных или точное вхождение.",
    "_material_patterns": "Regex для материала: ручные шаблоны или стем + ограниченный кириллический хвост.",
    "_keep_spans": "Непересекающиеся спаны; при конфликте выигрывает более длинный (longest match).",
    "_resolve": "Из (start, end, label) — список меток без дублей от пересечений.",
    "Gazetteer": "Извлечение colors/materials/length/size из title+description по vocabs.json.",
    "__init__": "Компилирует regex по словарям; порядок канонов — для стабильного формата сабмита.",
    "extract": "Главный API: нормализация, поиск слотов, флаги strict / canonical / material_scope (§9).",
    "strict_spans": "Символьные спаны для слабой токенной разметки §8a (только метки, прошедшие strict).",
    "_scan": "Все вхождения паттернов одного слота → список канонов.",
    "_scan_materials_scoped": "Материалы только в title или в окне состава (v4, material_scope).",
    "_sizes": "Размеры: буквы из vocabs, one size→OS, цифры после «размер» или в скобках.",
    "_strict_sizes": "Strict: OS сбрасывает прочие; отсекаем N см и буквы без контекста размера.",
    "_strict_materials": "Strict: бархатистый≠Бархат; размерная сетка≠ткань Сетка.",
    "_canonical": "Canonical (v3): синонимы цветов, правки кожи/денима/льна, outfit-цвета (§5).",
    "_in_vocab_order": "Дедупликация и сортировка меток как в vocabs.json.",
    "_material_span_ok": "Материал в description только у состава (%, «состав:», скобки).",
    "_letter_has_size_context": "Одиночная буква — размер только у маркера size/скобки.",
    "_number_is_only_centimeters": "Число size не берём, если везде только как обхват «N см».",
    "_setka_is_fabric": "Отличить ткань «сетка» от «размерной сетки».",
    "_drop_outfit_colors": "Цвет в конструкции лука («с синими джинсами») не атрибут товара.",
    "_span_is_outfit": "Проверка контекста лука для _drop_outfit_colors.",
    "_fix_leather": "Кожа vs Экокожа; снять Кожу при «на коже» / эко (§5).",
    "_leather_kind": "Тип вхождения кож*: товар, эко, имитация, на коже.",
    "_fix_denim": "Деним из джинсов в title; «с денимом» в описании — стилизация.",
    "_drop_linen_bag": "«Льняной мешок» — не материал Лен изделия.",
    "slots_to_json": "Формат Kaggle: слот → JSON-строка со списком канонов.",
}

BLOCK: dict[str, str] = {
    "_HAND_MATERIAL": "Ручные regex для материалов с богатой флективной.",
    "_COLOR_SPECIAL": "Цвета вне шаблона прилагательных.",
    "_ADJECTIVE_ENDINGS": "Окончания для генерации форм цветов.",
    "_LENGTH": "Поверхностные формы мини/миди/макси → канон length.",
    "_ONE_SIZE": "Англ. one size → OS.",
    "_SIZE_CUE": "Маркеры числового размера.",
    "_LETTER_CONTEXT": "Контекст буквенного размера.",
    "_GRID_SETKA": "«Размерная сетка» не материал Сетка.",
    "_COMPOSITION_MARK": "Маркеры состава (проценты, п/э).",
    "_COMPOSITION_HEAD": "Заголовок «состав:».",
    "MATCHER_RULE": "Описание правил для отчёта (документация).",
    "_COLOR_ALIASES": "Синонимы цветов + блокировки ложных срабатываний.",
    "_OUTFIT_PREP": "Предлог в конструкции лука.",
    "_OUTFIT_GARMENT": "Следующий предмет гардероба после цвета.",
    "_JEANS": "Джинсы в title.",
    "_DENIM_WORD": "Слово деним.",
    "_DENIM_STYLING": "«с/к деним» — образ.",
    "_LINEN_BAG": "«льнян… меш».",
}

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/product_ner/gazetteer.py"
OUT = ROOT / "notebooks/patch_colab/02b_gazetteer_cell_ru.py"

raw = SRC.read_text(encoding="utf-8").splitlines()
body = raw[raw.index("# Closed inflection for short lemmas. Longer stems use a bounded Cyrillic tail.") :]

out: list[str] = [
    "# @title §2b. Словарь атрибутов (Gazetteer strict)",
    '"""Извлечение colors/materials/length/size по vocabs.json (strict v2). Импорты — в §0."""',
    "",
    "_WS = re.compile(r\"\\s+\")",
    "",
    "",
    "def normalize_text(text: object) -> str:",
    '    """Нормализация строки перед поиском (lower, ё→е, пробелы)."""',
    "    if not isinstance(text, str):",
    '        text = "" if text is None else str(text)',
    '    text = text.strip().lower().replace("ё", "е")',
    "    return _WS.sub(\" \", text)",
    "",
    "",
]

def_name = re.compile(r"^(?P<ind>\s*)def (?P<name>\w+)")

for line in body:
    m = def_name.match(line)
    if m and m.group("name") in DOC:
        out.append(line)
        ind = m.group("ind")
        out.append(f'{ind}    """{DOC[m.group("name")]}"""')
        continue
    if line.startswith("class Gazetteer"):
        out.append(line)
        out.append(f'    """{DOC["Gazetteer"]}"""')
        continue
    key = line.split("=", 1)[0].strip()
    if key in BLOCK and line.startswith(key):
        out.append(f"# {BLOCK[key]}")
    out.append(line)

OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote", OUT, "lines", len(out))