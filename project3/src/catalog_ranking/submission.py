from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from catalog_ranking.data import format_product_ids, parse_id_list

COLUMNS = ("id", "product_ids")


def product_ids_cell(ids: list[str]) -> str:
    return format_product_ids(ids)


def validate_submission(
    submission: pd.DataFrame,
    test: pd.DataFrame,
    catalog_ids: set[str],
    *,
    top_k: int = 10,
) -> None:
    if list(submission.columns) != list(COLUMNS):
        raise ValueError(f"columns must be {list(COLUMNS)}; got {list(submission.columns)}")
    if len(submission) != len(test):
        raise ValueError(f"row count {len(submission)} != test {len(test)}")
    if submission["id"].duplicated().any():
        raise ValueError("submission has duplicate ids")
    if submission["id"].tolist() != test["id"].tolist():
        raise ValueError("submission id order does not match test")
    for row_id, raw in zip(submission["id"], submission["product_ids"], strict=True):
        tokens = parse_id_list(raw)
        if len(tokens) != top_k:
            raise ValueError(f"id {row_id}: expected {top_k} product_ids, got {len(tokens)}")
        if len(tokens) != len(set(tokens)):
            raise ValueError(f"id {row_id}: duplicate product_ids")
        unknown = [t for t in tokens if t not in catalog_ids]
        if unknown:
            raise ValueError(f"id {row_id}: unknown product_ids: {unknown[:5]}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_submission(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return sha256_file(path)


def write_meta(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


REGISTRY_NAME = "submission_registry.json"


def load_submission_registry(project_root: Path) -> dict:
    path = project_root / REGISTRY_NAME
    if not path.is_file():
        return {"entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("entries"), list):
        raise ValueError(f"{REGISTRY_NAME}: entries must be a list")
    return data


def _save_submission_registry(project_root: Path, registry: dict) -> None:
    path = project_root / REGISTRY_NAME
    path.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def publish_root_submission(
    canonical: Path,
    project_root: Path,
    experiment: str,
    *,
    digest: str | None = None,
    is_baseline: bool = False,
    also_submission_csv: bool = False,
) -> dict[str, str]:
    """Дублировать канонический CSV в корень project3 как submission_vN.csv.

    Номер vN закреплён за experiment: повторный прогон перезаписывает тот же файл.
    Новый experiment получает следующий свободный номер.
    """
    if digest is None:
        digest = sha256_file(canonical)
    registry = load_submission_registry(project_root)
    entries: list[dict] = registry["entries"]
    by_exp = {str(e["experiment"]): e for e in entries}

    if experiment in by_exp:
        version = int(by_exp[experiment]["version"])
    else:
        version = max((int(e["version"]) for e in entries), default=0) + 1
        entries.append(
            {
                "version": version,
                "experiment": experiment,
                "canonical": str(canonical.relative_to(project_root)).replace("\\", "/"),
            }
        )

    numbered = project_root / f"submission_v{version}.csv"
    numbered.write_bytes(canonical.read_bytes())
    if sha256_file(numbered) != digest:
        raise RuntimeError("root submission_v copy hash differs from canonical")

    extra: dict[str, str] = {"numbered": str(numbered.relative_to(project_root)).replace("\\", "/")}

    if is_baseline:
        baseline = project_root / "baseline_submission.csv"
        baseline.write_bytes(canonical.read_bytes())
        extra["baseline"] = str(baseline.relative_to(project_root))

    if also_submission_csv:
        final = project_root / "submission.csv"
        final.write_bytes(canonical.read_bytes())
        extra["submission"] = str(final.name)

    for entry in entries:
        if entry["experiment"] == experiment:
            entry["version"] = version
            entry["root_file"] = extra["numbered"]
            entry["sha256"] = digest
            entry["canonical"] = str(canonical.relative_to(project_root)).replace("\\", "/")
            if is_baseline:
                entry["baseline_file"] = extra.get("baseline", "baseline_submission.csv")
            break

    registry["entries"] = sorted(entries, key=lambda e: int(e["version"]))
    _save_submission_registry(project_root, registry)
    return extra