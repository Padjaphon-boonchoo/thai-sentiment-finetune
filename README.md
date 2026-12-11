# Thai Sentiment: Fine-tuning WangchanBERTa

Fine-tunes the Thai language model **WangchanBERTa** to classify Thai social-media text as positive, neutral, negative or question. It compares the model against a TF-IDF baseline, tracks experiments in **MLflow**, and serves the model as int8 **ONNX** through **FastAPI**, with no PyTorch needed at serving time.

[![CI](https://github.com/Padjaphon-boonchoo/thai-sentiment-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/thai-sentiment-finetune/actions/workflows/ci.yml)

> Seventh project in my portfolio. The earlier ones use pre-trained models or classic ML; this one **trains a transformer myself** and takes it all the way to a small, fast production artifact.

## Pipeline

```mermaid
flowchart LR
    D["Wisesight Sentiment<br/>26.7k Thai texts"] --> C["Dedup + remove<br/>train/test leakage"]
    C --> B["Baseline<br/>PyThaiNLP + TF-IDF + LogReg<br/>(laptop CPU)"]
    C --> F["Fine-tune WangchanBERTa<br/>3 learning rates<br/>(Kaggle GPU)"]
    B --> M["MLflow<br/>params + metrics"]
    F --> M
    F --> S["Pick best by<br/>validation macro-F1"]
    S --> O["ONNX export<br/>int8 quantization<br/>parity check vs PyTorch"]
    O --> A["FastAPI<br/>onnxruntime + tokenizers"]
```

## Data

[Wisesight Sentiment](https://huggingface.co/datasets/pythainlp/wisesight_sentiment) (CC0): Thai social-media posts and comments labelled `pos`, `neu`, `neg` or `q` (question).

| Split | Texts | pos | neu | neg | q |
|---|---:|---:|---:|---:|---:|
| train | 21,628 | 3,866 | 11,795 | 5,491 | 476 |
| validation | 2,404 | 434 | 1,291 | 637 | 42 |
| test | 2,671 | 478 | 1,453 | 683 | 57 |

Two things shape the setup:

- **Imbalance.** `neu` is 55% of the data and `q` is 2%. A model that always says `neu` gets 54% accuracy, so the main metric is **macro-F1**, which weighs each class equally.
- **Leakage.** 5 test texts and 1 validation text also appear in train. They are removed from train, along with 16 duplicates, before any training.

## Results

All numbers are on the held-out test set, which is used once, after every choice has been made on validation.

| Model | Test macro-F1 | Test accuracy | F1 pos | F1 neu | F1 neg | F1 q |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | 0.590 | 0.668 | 0.52 | 0.71 | 0.73 | 0.40 |
| WangchanBERTa (fine-tuned) | *training on Kaggle* | | | | | |

Error analysis (most common mistakes, confident mistakes): [docs/error_analysis.md](docs/error_analysis.md).

## How it works

**Baseline** ([baseline.py](src/thai_sentiment/baseline.py)). The text is split into Thai words with PyThaiNLP `newmm`, then TF-IDF on unigrams and bigrams feeds a class-balanced logistic regression. C is chosen on validation. It trains in under a minute on a laptop and is the model the API falls back to.

**Fine-tuning** ([train.py](src/thai_sentiment/train.py)). The model is [`airesearch/wangchanberta-base-att-spm-uncased`](https://huggingface.co/airesearch/wangchanberta-base-att-spm-uncased), about 110M parameters, pre-trained on 78 GB of Thai text. Training uses the Hugging Face `Trainer` with fp16, keeps the epoch with the best validation macro-F1, and logs to MLflow. WangchanBERTa expects lower-cased text with spaces written as the token `<_>`. [preprocess.py](src/thai_sentiment/preprocess.py) does this the same way for training and serving.

**Compute.** Fine-tuning runs on a free Kaggle or Colab T4 GPU: [kaggle/train_wangchanberta.ipynb](kaggle/train_wangchanberta.ipynb) clones this repo, runs the same CLI commands, tries three learning rates, and zips the results. The laptop only runs the baseline, the tests and the API.

**Serving** ([export_onnx.py](src/thai_sentiment/export_onnx.py), [predictor.py](src/thai_sentiment/predictor.py)). The best checkpoint is exported to ONNX and quantized to int8, which cuts it from 421 MB to about 107 MB. The export script checks that the ONNX model and PyTorch agree on 500 test texts before the model is used. The same check confirms that the lightweight `tokenizers` library gives exactly the same token ids as `transformers`, so the API needs only `onnxruntime` and `tokenizers`.

## API

```bash
uv sync
uv run uvicorn thai_sentiment.api:app --reload
```

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts": ["ร้านนี้อร่อยมาก บริการดีสุดๆ", "รอคิวนานมาก ไม่ประทับใจเลย", "สาขานี้เปิดกี่โมงคะ"]}'
```

`GET /health`, `GET /model`, and `POST /predict` (1–64 texts per call). The API loads the ONNX model from `models/onnx/` when it exists, and the committed baseline otherwise. Set `MODEL_BACKEND=baseline|onnx` to choose.

Docker:

```bash
docker build -t thai-sentiment .
docker run -p 8000:8000 thai-sentiment                                              # baseline
docker run -p 8000:8000 -v "$PWD/models/onnx:/app/models/onnx:ro" thai-sentiment    # fine-tuned
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra train            # training dependencies (torch, transformers, mlflow)
uv run thai-sentiment-data       # download the three splits
uv run thai-sentiment-baseline   # TF-IDF baseline -> models/baseline.joblib, reports/
uv run thai-sentiment-train      # fine-tune (use a GPU, see kaggle/)
uv run thai-sentiment-export     # ONNX int8 + parity check -> models/onnx/
uv run thai-sentiment-report     # charts + docs/error_analysis.md
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
```

CPU smoke test of the training code: `uv run thai-sentiment-train --limit 64 --max-steps 2 --batch-size 8`.

## Project layout

```
src/thai_sentiment/
  data.py         download, dedup, leakage removal
  preprocess.py   text cleaning shared by training and serving
  baseline.py     TF-IDF + logistic regression
  train.py        WangchanBERTa fine-tuning (Hugging Face Trainer + MLflow)
  export_onnx.py  ONNX export, int8 quantization, PyTorch parity check
  predictor.py    ONNX and baseline backends behind one interface
  api.py          FastAPI service
  report.py       charts and error analysis
kaggle/           GPU training notebook
tests/            preprocessing, metrics, leakage, API
```
