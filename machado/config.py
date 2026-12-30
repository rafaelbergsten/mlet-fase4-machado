"""Paths, model identifiers and fixed settings shared by training, evaluation and the app."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_CORPUS_PATH = ROOT / "data" / "raw" / "machado_corpus.jsonl"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLIT_PATHS = {split: PROCESSED_DIR / f"{split}.jsonl" for split in ("train", "validation", "test")}
CORPUS_REPORT_PATH = PROCESSED_DIR / "corpus_report.json"

MODELS_DIR = ROOT / "models"
TRAINING_RUNS_DIR = MODELS_DIR / "runs"
FINE_TUNED_DIR = MODELS_DIR / "tucano-160m-machado"
METADATA_PATH = MODELS_DIR / "metadata.json"
NGRAM_INDEX_PATH = MODELS_DIR / "train_ngrams.npy"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "docs" / "figures"

CORPUS_DATASET_ID = "ronenfilho/machado-de-assis-corpus"
CORPUS_DATASET_REVISION = "7f637594fde21c19bd68cf50d1db207d595d32ac"

BASE_MODEL_ID = "TucanoBR/Tucano-160m"
BASE_MODEL_REVISION = "6331cbef9933c05d8d0c8ae5ee23ed2570f06571"

SEED = 42
BLOCK_SIZE = 512
ORIGINALITY_NGRAM = 8

JUDGE_MODEL_ID = "TucanoBR/Tucano-630m"
JUDGE_MODEL_REVISION = "37baa750655d7ee54a542a41a0dc7ffb372135e7"

FINE_TUNED_REPO_ID = "raftechx42/tucano-160m-machado"
