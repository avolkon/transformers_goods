from catalog_ranking.metrics import ndcg_at_k, ranking_report


def test_ndcg_perfect_top10():
    ranked = [f"{i}" for i in range(10)]
    relevant = set(ranked)
    assert ndcg_at_k(ranked, relevant, k=10) == 1.0


def test_ndcg_partial():
    ranked = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    relevant = {"3", "9"}
    score = ndcg_at_k(ranked, relevant, k=10)
    assert score is not None
    assert 0.0 < score < 1.0


def test_ndcg_no_relevant_excluded():
    assert ndcg_at_k(["1"], set(), k=10) is None


def test_ranking_report_keys():
    report = ranking_report([["1", "2"]], [{"1"}], k=10)
    assert report["ndcg@10"] == 1.0
    assert report["mrr@10"] == 1.0
    assert report["recall@10"] == 1.0