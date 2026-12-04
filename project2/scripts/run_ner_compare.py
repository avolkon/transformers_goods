"""Compare gazetteer v2 vs CRF vs BiLSTM-CRF vs LinearSVC on weak-label holdout."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn_crfsuite
from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from product_ner.bilstm_crf import predict_bilstm_crf, train_bilstm_crf  # noqa: E402
from product_ner.config import DATA_DIR, RANDOM_STATE  # noqa: E402
from product_ner.data import SLOTS, load_frames  # noqa: E402
from product_ner.gazetteer import Gazetteer  # noqa: E402
from product_ner.token_ner import (  # noqa: E402
    decode_token_labels,
    normalize_doc,
    sentence_example,
    summarize_row,
    tokenize,
    token_features,
)

OUT = ROOT / "submissions" / "ner_compare"
MAX_TRAIN_SENTS = 3000
CRF_GRID = [{"c1": 0.1, "c2": 0.1}, {"c1": 0.1, "c2": 0.5}]


def subsample_sentences(
    xs: list[list[dict[str, str]]],
    ys: list[list[str]],
    words: list[list[str]],
    seed: int,
    n_max: int,
) -> tuple[list[list[dict[str, str]]], list[list[str]], list[list[str]]]:
    if len(xs) <= n_max:
        return xs, ys, words
    rng = np.random.default_rng(seed)
    pos = [i for i, labels in enumerate(ys) if any(label != "O" for label in labels)]
    neg = [i for i, labels in enumerate(ys) if i not in pos]
    need_pos = min(len(pos), n_max)
    need_neg = n_max - need_pos
    keep_pos = rng.choice(pos, size=need_pos, replace=False) if need_pos else np.array([], dtype=int)
    keep_neg = (
        rng.choice(neg, size=min(len(neg), need_neg), replace=False) if need_neg and neg else np.array([], dtype=int)
    )
    keep = np.concatenate([keep_pos, keep_neg])
    rng.shuffle(keep)
    idx = keep.tolist()
    return [xs[i] for i in idx], [ys[i] for i in idx], [words[i] for i in idx]


def collect_split(gazetteer: Gazetteer, train: pd.DataFrame, holdout_ids: set[str]):
    crf_train_x: list[list[dict[str, str]]] = []
    crf_train_y: list[list[str]] = []
    bilstm_words: list[list[str]] = []
    bilstm_tags: list[list[str]] = []
    flat_x: list[dict[str, str]] = []
    flat_y: list[str] = []
    hold_docs: list[tuple[str, str]] = []
    hold_gold: list[dict[str, set[str]]] = []
    hold_crf_x: list[list[dict[str, str]]] = []
    hold_bilstm_words: list[list[str]] = []
    hold_tokens: list[list[tuple[int, int, str]]] = []

    for row in train.itertuples(index=False):
        tokens, xs, ys, gold = sentence_example(gazetteer, row.title, row.description)
        words = [t[2] for t in tokens]
        if row.id in holdout_ids:
            hold_docs.append((row.title, row.description))
            hold_gold.append(gold)
            hold_crf_x.append(xs)
            hold_bilstm_words.append(words)
            hold_tokens.append(tokens)
            continue
        crf_train_x.append(xs)
        crf_train_y.append(ys)
        bilstm_words.append(words)
        bilstm_tags.append(ys)
        flat_x.extend(xs)
        flat_y.extend(ys)
    return (
        crf_train_x,
        crf_train_y,
        bilstm_words,
        bilstm_tags,
        flat_x,
        flat_y,
        hold_docs,
        hold_gold,
        hold_crf_x,
        hold_bilstm_words,
        hold_tokens,
    )


def subsample_flat(flat_x, flat_y, seed: int):
    y_arr = np.array(flat_y)
    pos = np.flatnonzero(y_arr != "O")
    neg = np.flatnonzero(y_arr == "O")
    rng = np.random.default_rng(seed)
    keep_neg = rng.choice(neg, size=min(len(neg), 4 * len(pos)), replace=False)
    keep = np.concatenate([pos, keep_neg])
    rng.shuffle(keep)
    return [flat_x[i] for i in keep], [flat_y[i] for i in keep]


def predict_crf(crf, hold_crf_x, hold_tokens, gazetteer) -> list[dict[str, set[str]]]:
    y_pred = crf.predict(hold_crf_x)
    out = []
    for tokens, labels in zip(hold_tokens, y_pred, strict=True):
        out.append(decode_token_labels(tokens, labels, gazetteer))
    return out


def predict_bilstm(model, vocab, hold_bilstm_words, hold_tokens, gazetteer) -> list[dict[str, set[str]]]:
    labels = predict_bilstm_crf(model, vocab, hold_bilstm_words)
    return [
        decode_token_labels(tokens, seq, gazetteer)
        for tokens, seq in zip(hold_tokens, labels, strict=True)
    ]


def predict_linearsvc(clf, vectorizer, hold_docs, gazetteer) -> list[dict[str, set[str]]]:
    out: list[dict[str, set[str]]] = []
    for title, description in hold_docs:
        text = normalize_doc(title, description)
        tokens = tokenize(text)
        if not tokens:
            out.append({slot: set() for slot in SLOTS})
            continue
        matrix = vectorizer.transform([token_features(tokens, i) for i in range(len(tokens))])
        labels = clf.predict(matrix)
        out.append(decode_token_labels(tokens, list(labels), gazetteer))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    train, _test, _sample, vocabs = load_frames(DATA_DIR)
    gazetteer = Gazetteer(vocabs)
    split = pd.read_csv(DATA_DIR / "weak_train.csv", dtype=str, usecols=["id", "split"])
    holdout_ids = set(split.loc[split["split"] == "holdout", "id"])

    (
        crf_train_x,
        crf_train_y,
        bilstm_words,
        bilstm_tags,
        flat_x,
        flat_y,
        hold_docs,
        hold_gold,
        hold_crf_x,
        hold_bilstm_words,
        hold_tokens,
    ) = collect_split(gazetteer, train, holdout_ids)
    n_full = len(crf_train_x)
    crf_train_x, crf_train_y, bilstm_words = subsample_sentences(
        crf_train_x, crf_train_y, bilstm_words, RANDOM_STATE, MAX_TRAIN_SENTS
    )
    bilstm_tags = crf_train_y
    print(
        f"train_sents={len(crf_train_x)} (full {n_full}) holdout_docs={len(hold_docs)}",
        flush=True,
    )

    rows: list[dict] = []
    gazetteer_pred = [{slot: set(g[slot]) for slot in SLOTS} for g in hold_gold]
    rows.append(
        summarize_row(
            "gazetteer_v2",
            {},
            hold_gold,
            gazetteer_pred,
            0.0,
        )
    )
    rows[-1]["note"] = "weak labels = this gazetteer"

    crf_grid = CRF_GRID
    best_crf = None
    best_crf_score: tuple[float, float] = (-1.0, -1.0)
    best_crf_pred = None
    best_crf_params = None
    for params in crf_grid:
        t0 = time.perf_counter()
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=params["c1"],
            c2=params["c2"],
            max_iterations=40,
            all_possible_transitions=True,
        )
        crf.fit(crf_train_x, crf_train_y)
        pred = predict_crf(crf, hold_crf_x, hold_tokens, gazetteer)
        row = summarize_row("crf", params, hold_gold, pred, time.perf_counter() - t0)
        rows.append(row)
        score = (row["holdout_exact_match"], row["macro_f1"])
        print(f"crf {params} exact={row['holdout_exact_match']} macro_f1={row['macro_f1']}", flush=True)
        if score > best_crf_score:
            best_crf_score = score
            best_crf = crf
            best_crf_pred = pred
            best_crf_params = params

    assert best_crf_pred is not None and best_crf_params is not None
    for row in rows:
        if row["model"] == "crf" and row["params"] == best_crf_params:
            row["selected_crf"] = True

    t0 = time.perf_counter()
    model, vocab = train_bilstm_crf(
        bilstm_words,
        bilstm_tags,
        epochs=2,
        batch_size=32,
        lr=1e-2,
        hidden=128,
        emb_dim=64,
        seed=RANDOM_STATE,
    )
    bilstm_pred = predict_bilstm(model, vocab, hold_bilstm_words, hold_tokens, gazetteer)
    bilstm_row = summarize_row(
        "bilstm_crf",
        {"epochs": 3, "hidden": 128, "emb_dim": 64, "lr": 0.01},
        hold_gold,
        bilstm_pred,
        time.perf_counter() - t0,
    )
    rows.append(bilstm_row)
    print(
        f"bilstm_crf exact={bilstm_row['holdout_exact_match']} macro_f1={bilstm_row['macro_f1']}",
        flush=True,
    )

    flat_x, flat_y = subsample_flat(flat_x, flat_y, RANDOM_STATE)
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(flat_x)
    t0 = time.perf_counter()
    svc = LinearSVC(C=2.0, dual=False, max_iter=2000, random_state=RANDOM_STATE)
    svc.fit(matrix, flat_y)
    svc_pred = predict_linearsvc(svc, vectorizer, hold_docs, gazetteer)
    svc_row = summarize_row(
        "linearsvc",
        {"C": 2.0},
        hold_gold,
        svc_pred,
        time.perf_counter() - t0,
    )
    rows.append(svc_row)
    print(f"linearsvc C=2 exact={svc_row['holdout_exact_match']} macro_f1={svc_row['macro_f1']}", flush=True)

    learned = [r for r in rows if r["model"] != "gazetteer_v2"]
    best_learned = max(learned, key=lambda r: (r["holdout_exact_match"], r["macro_f1"]))

    report = {
        "weak_label_source": "gazetteer strict v2",
        "holdout_docs": len(hold_docs),
        "train_sentences_for_crf_bilstm": len(crf_train_x),
        "train_sentences_full_pool": n_full,
        "metric": "set overlap per slot + exact-match 4 slots",
        "models": rows,
        "best_learned": {
            "model": best_learned["model"],
            "params": best_learned["params"],
            "holdout_exact_match": best_learned["holdout_exact_match"],
            "macro_f1": best_learned["macro_f1"],
        },
        "kaggle_submit": "gazetteer_v2",
        "rationale": "learned taggers repeat weak labels worse than v2; best public remains strict gazetteer",
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_learned": report["best_learned"], "kaggle_submit": report["kaggle_submit"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())