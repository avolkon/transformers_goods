from pathlib import Path

import pandas as pd
import pytest

from catalog_ranking.data import catalog_id_set, load_catalog, load_test
from catalog_ranking.submission import validate_submission


@pytest.fixture(scope="module")
def catalog_and_test():
    data = Path(__file__).resolve().parents[1] / "data"
    catalog = load_catalog(data)
    test = load_test(data)
    return catalog, test


def test_validate_rejects_wrong_count(catalog_and_test):
    catalog, test = catalog_and_test
    catalog_ids = catalog_id_set(catalog)
    pid = catalog["product_id"].iloc[0]
    bad = pd.DataFrame({"id": test["id"], "product_ids": [f"{pid} {pid}"] * len(test)})
    with pytest.raises(ValueError, match="expected 10"):
        validate_submission(bad, test, catalog_ids)