"""Inference backends behind one interface, so the API does not care which model is loaded.

- OnnxPredictor: fine-tuned WangchanBERTa as int8 ONNX (onnxruntime + tokenizers only).
- BaselinePredictor: TF-IDF + logistic regression joblib, small enough to ship in the repo.
"""

import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from thai_sentiment.config import BASELINE_PATH, LABELS, ONNX_DIR
from thai_sentiment.preprocess import for_wangchanberta


class Predictor(Protocol):
    name: str
    labels: tuple[str, ...]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


class OnnxPredictor:
    def __init__(self, model_dir: Path = ONNX_DIR, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta = json.loads((model_dir / "labels.json").read_text())
        self.labels = tuple(meta["labels"])
        self.name = "wangchanberta-onnx-" + ("int8" if meta.get("quantized", True) else "fp32")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=meta["max_length"])
        self.tokenizer.enable_padding(pad_id=meta["pad_id"], pad_token="<pad>")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch([for_wangchanberta(t) for t in texts])
        feeds = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feeds)[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class BaselinePredictor:
    def __init__(self, path: Path = BASELINE_PATH):
        import joblib

        self.model = joblib.load(path)
        self.labels = LABELS
        self.name = "tfidf-logreg"

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(texts)


def load_predictor() -> Predictor:
    """ONNX model if present (MODEL_DIR env var or models/onnx), else the baseline."""
    choice = os.environ.get("MODEL_BACKEND", "auto")
    model_dir = Path(os.environ.get("MODEL_DIR", ONNX_DIR))
    if choice == "onnx" or (choice == "auto" and (model_dir / "model.onnx").exists()):
        return OnnxPredictor(model_dir)
    return BaselinePredictor()
