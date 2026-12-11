"""Export a fine-tuned checkpoint to ONNX, quantize it to int8, and check it agrees with PyTorch.

Output folder (default models/onnx/) holds everything the API needs and nothing else:
model.onnx (int8 unless --no-quantize), tokenizer.json and labels.json. Serving then needs only onnxruntime
and tokenizers, not torch or transformers.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from thai_sentiment.config import LABELS, MAX_LENGTH, MODELS_DIR, ONNX_DIR, REPORTS_DIR
from thai_sentiment.data import load_split
from thai_sentiment.metrics import score
from thai_sentiment.preprocess import for_wangchanberta


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(checkpoint: Path, out_dir: Path, quantize: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    sample = tokenizer(["ตัวอย่าง<_>ข้อความ", "สั้น"], padding=True, return_tensors="pt")

    fp32_path = out_dir / "model.fp32.onnx"
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("sequence")
    torch.onnx.export(
        _LogitsOnly(model),
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        external_data=False,
    )
    final_path = out_dir / "model.onnx"
    if quantize:
        quantize_dynamic(str(fp32_path), str(final_path), weight_type=QuantType.QInt8, per_channel=True)
        fp32_path.unlink()
    else:
        fp32_path.replace(final_path)
    for leftover in out_dir.glob("*.data"):
        leftover.unlink()

    shutil.copy(Path(checkpoint) / "tokenizer.json", out_dir / "tokenizer.json")
    pad_id = tokenizer.pad_token_id
    (out_dir / "labels.json").write_text(
        json.dumps(
            {"labels": list(LABELS), "max_length": MAX_LENGTH, "pad_id": pad_id, "quantized": quantize}, indent=2
        )
    )
    return final_path


def compare(checkpoint: Path, out_dir: Path, n: int) -> dict:
    """Score PyTorch fp32 and the exported ONNX model on the first n test texts, one text at a time like the API."""
    from thai_sentiment.predictor import OnnxPredictor

    test = load_split("test").head(n)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    onnx = OnnxPredictor(out_dir)

    torch_pred, onnx_pred, torch_ms, onnx_ms, same_ids = [], [], 0.0, 0.0, 0
    for text in test["text"]:
        enc = tokenizer(for_wangchanberta(text), truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        same_ids += enc["input_ids"][0].tolist() == onnx.tokenizer.encode(for_wangchanberta(text)).ids
        start = time.perf_counter()
        with torch.no_grad():
            torch_pred.append(int(model(**enc).logits.argmax(-1)))
        torch_ms += time.perf_counter() - start
        start = time.perf_counter()
        onnx_pred.append(int(np.argmax(onnx.predict_proba([text])[0])))
        onnx_ms += time.perf_counter() - start

    return {
        "n_texts": n,
        "same_token_ids": same_ids,
        "agreement": round(float(np.mean(np.array(torch_pred) == np.array(onnx_pred))), 4),
        "torch_fp32_macro_f1": score(test["label"], torch_pred)["macro_f1"],
        "onnx_macro_f1": score(test["label"], onnx_pred)["macro_f1"],
        "torch_fp32_ms_per_text": round(torch_ms / n * 1000, 2),
        "onnx_ms_per_text": round(onnx_ms / n * 1000, 2),
        "torch_fp32_mb": round(sum(f.stat().st_size for f in Path(checkpoint).glob("*.safetensors")) / 1e6, 1),
        "onnx_mb": round((out_dir / "model.onnx").stat().st_size / 1e6, 1),
        "cpu_count": os.cpu_count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "wangchanberta" / "final")
    parser.add_argument("--out", type=Path, default=ONNX_DIR)
    parser.add_argument("--no-quantize", action="store_true", help="keep fp32 weights (4x larger, exact)")
    parser.add_argument("--compare", type=int, default=500, help="test texts for the PyTorch vs ONNX check (0 = skip)")
    args = parser.parse_args()

    path = export(args.checkpoint, args.out, quantize=not args.no_quantize)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")
    if args.compare:
        result = compare(args.checkpoint, args.out, args.compare)
        print(json.dumps(result, indent=2))
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "onnx_comparison.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
