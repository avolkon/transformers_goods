"""Token NER helpers and holdout metrics (weak labels from gazetteer v2)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from product_ner.data import SLOTS
from product_ner.gazetteer import Gazetteer
from product_ner.text import normalize_text

TOKEN = re.compile(r"[0-9a-zа-я]+")


def tokenize(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN.finditer(text)]


def token_features(tokens: list[tuple[int, int, str]], index: int) -> dict[str, str]:
    word = tokens[index][2]
    prev = tokens[index - 1][2] if index else "<BOS>"
    nxt = tokens[index + 1][2] if index + 1 < len(tokens) else "<EOS>"
    return {
        "w": word,
        "pre": prev,
        "nxt": nxt,
        "suf3": word[-3:],
        "pre3": word[:3],
        "digit": "1" if word.isdigit() else "0",
        "short": "1" if len(word) <= 2 else "0",
    }


def label_token(start: int, end: int, spans: list[tuple[int, int, str, str]]) -> str:
    best = "O"
    best_len = -1
    for span_start, span_end, slot, label in spans:
        if start < span_end and end > span_start and span_end - span_start > best_len:
            best = f"{slot}|{label}"
            best_len = span_end - span_start
    return best


def sentence_example(
    gazetteer: Gazetteer, title: str, description: str
) -> tuple[list[tuple[int, int, str]], list[dict[str, str]], list[str], dict[str, set[str]]]:
    text, spans = gazetteer.strict_spans(title, description)
    tokens = tokenize(text)
    xs = [token_features(tokens, i) for i in range(len(tokens))]
    ys = [label_token(start, end, spans) for start, end, _word in tokens]
    gold = {slot: set(gazetteer.extract(title, description, strict=True)[slot]) for slot in SLOTS}
    return tokens, xs, ys, gold


def prf_slot_sets(
    gold: list[dict[str, set[str]]], pred: list[dict[str, set[str]]]
) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for slot in SLOTS:
        tp = fp = fn = 0
        for truth, guess in zip(gold, pred, strict=True):
            tp += len(truth[slot] & guess[slot])
            fp += len(guess[slot] - truth[slot])
            fn += len(truth[slot] - guess[slot])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[slot] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return report


def exact_match(gold: list[dict[str, set[str]]], pred: list[dict[str, set[str]]]) -> float:
    hits = sum(1 for truth, guess in zip(gold, pred, strict=True) if all(truth[s] == guess[s] for s in SLOTS))
    return hits / len(gold) if gold else 0.0


def macro_f1(per_slot: dict[str, dict[str, float]]) -> float:
    return sum(per_slot[slot]["f1"] for slot in SLOTS) / len(SLOTS)


def decode_token_labels(tokens: list[tuple[int, int, str]], labels: list[str], gazetteer: Gazetteer) -> dict[str, set[str]]:
    found: dict[str, list[str]] = {slot: [] for slot in SLOTS}
    for (_start, _end, _word), raw in zip(tokens, labels, strict=True):
        if raw == "O" or "|" not in raw:
            continue
        slot, label = raw.split("|", 1)
        if slot in found and label in gazetteer.order[slot]:
            found[slot].append(label)
    ordered = {slot: gazetteer._in_vocab_order(slot, vals) for slot, vals in found.items()}
    return {slot: set(ordered[slot]) for slot in SLOTS}


def normalize_doc(title: object, description: object) -> str:
    return normalize_text(f"{title or ''} {description or ''}")


def summarize_row(name: str, params: dict[str, Any], gold, pred, seconds: float) -> dict:
    per_slot = prf_slot_sets(gold, pred)
    return {
        "model": name,
        "params": params,
        "holdout_exact_match": round(exact_match(gold, pred), 4),
        "macro_f1": round(macro_f1(per_slot), 4),
        "per_slot": per_slot,
        "fit_seconds": round(seconds, 1),
    }