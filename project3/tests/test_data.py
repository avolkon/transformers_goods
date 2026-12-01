from catalog_ranking.data import parse_id_list
from catalog_ranking.text import normalize_text


def test_parse_id_list():
    assert parse_id_list("159482 351683") == ["159482", "351683"]
    assert parse_id_list("") == []


def test_normalize_yo():
    assert normalize_text("Ёлка ёжик") == "елка ежик"


def test_title_repeat():
    import pandas as pd

    from catalog_ranking.text import build_catalog_doc

    row = pd.Series(
        {
            "title": "Кожаная юбка",
            "description": "длинный текст описания карточки",
            "subject": "юбки",
            "category": "одежда",
            "color": "[]",
            "length": "[]",
            "material": "[]",
        }
    )
    once = build_catalog_doc(row, title_repeat=1)
    thrice = build_catalog_doc(row, title_repeat=3)
    assert once.count("кожаная") == 1
    assert thrice.count("кожаная") == 3