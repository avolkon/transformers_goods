from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SUBMISSIONS_DIR = ROOT / "submissions"
MODELS_DIR = ROOT / "models_saved"
ARTIFACTS_DIR = ROOT / "artifacts"

RANDOM_SEED = 42
TOP_K_SUBMIT = 10
N_FOLDS = 5
N_REPEATS = 3
CANDIDATE_K = 200
RRF_K = 60

BM25_K1 = 1.5
BM25_B = 0.75

DOC_FIELDS = ("title", "description", "subject", "category", "attrs")
TITLE_REPEAT = 1

DENSE_MODEL_NAME = "intfloat/multilingual-e5-small"
DENSE_BATCH_SIZE = 64
