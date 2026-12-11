"""Paths, labels and model names shared by every step."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"

DATASET_ID = "pythainlp/wisesight_sentiment"
SPLITS = ("train", "validation", "test")
PARQUET_URL = (
    "https://huggingface.co/datasets/{dataset}/resolve/main/wisesight_sentiment/{split}-00000-of-00001.parquet"
)

# Order matches the integer labels in the dataset.
LABELS = ("pos", "neu", "neg", "q")
LABEL_NAMES_TH = {"pos": "เชิงบวก", "neu": "เป็นกลาง", "neg": "เชิงลบ", "q": "คำถาม"}

BASE_MODEL = "airesearch/wangchanberta-base-att-spm-uncased"
MAX_LENGTH = 128

BASELINE_PATH = MODELS_DIR / "baseline.joblib"
ONNX_DIR = MODELS_DIR / "onnx"
