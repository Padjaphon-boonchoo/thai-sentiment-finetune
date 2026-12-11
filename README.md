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
| TF-IDF + LogReg (baseline) | 0.590 | 0.668 | 0.52 | 0.71 | 0.73 | 0.40 |
| **WangchanBERTa fine-tuned (PyTorch fp32)** | **0.674** | **0.758** | 0.55 | 0.80 | 0.81 | 0.53 |
| WangchanBERTa as int8 ONNX (what the API serves) | 0.658 | 0.753 | 0.52 | 0.80 | 0.80 | 0.51 |

![Test F1 per class](docs/model_comparison.png)

Fine-tuning lifts macro-F1 by **+0.084** and accuracy by **+9 points** over the baseline. The `q` (question) class gains the most (F1 0.40 to 0.53), even though it has only 468 training examples.

**Learning-rate sweep** (3 epochs, batch 32, T4 GPU, about 7 minutes per run). The learning rate is chosen on validation only:

| Learning rate | Val macro-F1 | Test macro-F1 |
|---|---:|---:|
| 2e-5 | 0.588 | 0.604 |
| 3e-5 | 0.610 | 0.647 |
| **5e-5 (chosen)** | **0.633** | **0.674** |

**Serving trade-off** (int8 ONNX vs the fp32 PyTorch model):

| | PyTorch fp32 | ONNX int8 |
|---|---:|---:|
| Model size | 421 MB | 108 MB |
| Latency, 1 text, 2-core Colab CPU | 140 ms | 58 ms |
| Latency, 1 text, Apple M2 CPU | | 8.6 ms |
| Test macro-F1 | 0.674 | 0.658 |
| Same prediction as fp32 | | 93.9% of texts |

What I learned:

- **The pre-trained model is worth it, but it is not magic.** Error drops from 33% to 24%. Most of the remaining mistakes are between `pos`/`neg` and `neu` (86% of errors, see the confusion matrices below). Mild opinions are hard, and the labels themselves are noisy: in [docs/error_analysis.md](docs/error_analysis.md), a complaint that airport staff are rude is labelled `pos`, and *"บาร์บีก้อนเละอ่ะ 😑"* is labelled `neu`.
- **The best learning rate is the largest one I tried.** Validation macro-F1 rises at every step from 2e-5 to 5e-5, so the true optimum may be higher, or may need more epochs. That is the next experiment, not a conclusion.
- **Quantization has a measurable price.** int8 makes the model 4x smaller and 2.4x faster on CPU but costs 0.016 macro-F1, and changes 6% of predictions (163 texts). Those are mostly texts where the model was already unsure: their median fp32 confidence is 0.55, against 0.89 for the predictions that did not change. For a sentiment dashboard that is a good trade; for a decision about one customer it might not be. `thai-sentiment-export --no-quantize` keeps fp32.
- **The tokenizer can break silently.** WangchanBERTa needs spaces written as `<_>`. On Colab, a protobuf version mismatch made the tokenizer fail to load. The training notebook now checks that the tokenizer loads before it trains anything, and the export step checks that the token ids match on 500 texts.

![Confusion matrices](docs/confusion_matrices.png)

## How it works

**Baseline** ([baseline.py](src/thai_sentiment/baseline.py)). The text is split into Thai words with PyThaiNLP `newmm`, then TF-IDF on unigrams and bigrams feeds a class-balanced logistic regression. C is chosen on validation. It trains in under a minute on a laptop and is the model the API falls back to.

**Fine-tuning** ([train.py](src/thai_sentiment/train.py)). The model is [`airesearch/wangchanberta-base-att-spm-uncased`](https://huggingface.co/airesearch/wangchanberta-base-att-spm-uncased), about 110M parameters, pre-trained on 78 GB of Thai text. Training uses the Hugging Face `Trainer` with fp16, keeps the epoch with the best validation macro-F1, and logs to MLflow. WangchanBERTa expects lower-cased text with spaces written as the token `<_>`. [preprocess.py](src/thai_sentiment/preprocess.py) does this the same way for training and serving.

**Compute.** Fine-tuning runs on a free Kaggle or Colab T4 GPU: [kaggle/train_wangchanberta.ipynb](kaggle/train_wangchanberta.ipynb) clones this repo, runs the same CLI commands, tries three learning rates, and zips the results. The laptop only runs the baseline, the tests and the API.

**Serving** ([export_onnx.py](src/thai_sentiment/export_onnx.py), [predictor.py](src/thai_sentiment/predictor.py)). The best checkpoint is exported to ONNX and quantized to int8 (421 MB to 108 MB). Before the model is used, the export script compares the ONNX model with PyTorch on 500 test texts. The same check confirms that the lightweight `tokenizers` library gives exactly the same token ids as `transformers`, so the API needs only `onnxruntime` and `tokenizers`.

## API

```bash
uv sync
uv run thai-sentiment-fetch-model     # fine-tuned int8 ONNX (89 MB) from the v0.1.0 release, SHA-256 checked
uv run uvicorn thai_sentiment.api:app --reload
```

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts": ["ร้านนี้อร่อยมาก บริการดีสุดๆ", "รอคิวนานมาก ไม่ประทับใจเลย", "สาขานี้เปิดกี่โมงคะ"]}'
```

Labels returned by the fine-tuned model: `pos` 0.98, `neg` 0.99, and `neu` 0.54 for the opening-hours question. That third one is wrong: `q → neu` is the most common mistake for the question class (see [error analysis](docs/error_analysis.md)), which has only 468 training examples.

`GET /health`, `GET /model`, and `POST /predict` (1–64 texts per call). The API loads the ONNX model from `models/onnx/` when it exists, and the committed baseline otherwise. Set `MODEL_BACKEND=baseline|onnx` to choose. The model is also attached to the [v0.1.0 release](https://github.com/Padjaphon-boonchoo/thai-sentiment-finetune/releases/tag/v0.1.0).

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
  fetch_model.py  download the released ONNX model
kaggle/           GPU training notebook
tests/            preprocessing, metrics, leakage, API
```
