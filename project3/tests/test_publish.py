from pathlib import Path

from catalog_ranking.submission import load_submission_registry, publish_root_submission, sha256_file


def test_publish_increments_version(tmp_path: Path):
    root = tmp_path / "proj"
    root.mkdir()
    canon = root / "submissions" / "a" / "submission.csv"
    canon.parent.mkdir(parents=True)
    canon.write_text("id,product_ids\n1,2 3 4 5 6 7 8 9 10 11\n", encoding="utf-8")
    d = sha256_file(canon)
    r1 = publish_root_submission(canon, root, "exp_a", digest=d, is_baseline=True)
    assert r1["numbered"] == "submission_v1.csv"
    assert (root / "baseline_submission.csv").is_file()

    canon_b = root / "submissions" / "b" / "submission.csv"
    canon_b.parent.mkdir(parents=True)
    canon_b.write_text("id,product_ids\nx,y\n", encoding="utf-8")
    d2 = sha256_file(canon_b)
    r2 = publish_root_submission(canon_b, root, "exp_b", digest=d2)
    assert r2["numbered"] == "submission_v2.csv"
    reg = load_submission_registry(root)
    assert len(reg["entries"]) == 2