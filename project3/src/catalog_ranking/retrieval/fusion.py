from __future__ import annotations


def rrf_fuse(*ranked_lists: list[str], k: int = 60, top_n: int = 10) -> list[str]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.keys(), key=lambda p: scores[p], reverse=True)
    return ordered[:top_n]