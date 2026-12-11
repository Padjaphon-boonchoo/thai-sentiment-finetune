"""Fine-tune WangchanBERTa (or any Hugging Face encoder) on Wisesight Sentiment.

Picks the epoch with the best validation macro-F1, scores it once on test, and writes
the model, metrics and per-text test predictions. Needs the `train` extra; a GPU is
strongly recommended (see kaggle/). `--limit` and `--max-steps` make a CPU smoke test.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from thai_sentiment.config import (
    BASE_MODEL,
    LABELS,
    MAX_LENGTH,
    MODELS_DIR,
    REPORTS_DIR,
    ROOT,
)
from thai_sentiment.data import load_splits
from thai_sentiment.metrics import flat, score
from thai_sentiment.preprocess import for_wangchanberta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--output", type=Path, default=MODELS_DIR / "wangchanberta")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=MAX_LENGTH)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="use only the first N rows of each split")
    p.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke tests)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--report-name", default="wangchanberta", help="prefix of the files written to reports/")
    return p.parse_args()


def to_dataset(df, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}), preserve_index=False)
    return ds.map(
        lambda b: tokenizer([for_wangchanberta(t) for t in b["text"]], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "wisesight-sentiment")

    splits = load_splits()
    if args.limit:
        splits = {k: v.head(args.limit) for k, v in splits.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    )
    train_ds, val_ds, test_ds = (
        to_dataset(splits[s], tokenizer, args.max_length) for s in ("train", "validation", "test")
    )

    def compute_metrics(pred) -> dict:
        return flat(score(pred.label_ids, pred.predictions.argmax(axis=-1)))

    run_name = args.run_name or f"{args.model.split('/')[-1]}-lr{args.lr}-ep{args.epochs:g}"
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        run_name=run_name,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=args.warmup_ratio,  # transformers>=5: a float in [0, 1) is a ratio of total steps
        weight_decay=args.weight_decay,
        eval_strategy="epoch" if args.max_steps < 0 else "steps",
        save_strategy="epoch" if args.max_steps < 0 else "steps",
        eval_steps=None if args.max_steps < 0 else args.max_steps,
        save_steps=None if args.max_steps < 0 else args.max_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to=["mlflow"],
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    start = time.perf_counter()
    trainer.train()
    train_minutes = (time.perf_counter() - start) / 60

    val_metrics = trainer.evaluate()
    start = time.perf_counter()
    logits = trainer.predict(test_ds).predictions
    ms_per_text = (time.perf_counter() - start) / len(test_ds) * 1000
    proba = torch.softmax(torch.from_numpy(logits).float(), dim=-1).numpy()
    test_metrics = score(splits["test"]["label"], proba.argmax(axis=1))
    print(f"test macro-F1={test_metrics['macro_f1']:.4f} accuracy={test_metrics['accuracy']:.4f}")

    final_dir = args.output / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    shutil.rmtree(args.output / "checkpoints", ignore_errors=True)  # optimizer states, ~1.3 GB each

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    result = {
        "model": args.model,
        "run_name": run_name,
        "params": {k: v for k, v in vars(args).items() if k not in {"output", "run_name", "report_name"}},
        "val_macro_f1": round(float(val_metrics["eval_macro_f1"]), 4),
        "test": test_metrics,
        "device": device,
        "train_minutes": round(train_minutes, 1),
        "ms_per_text_eval": round(ms_per_text, 3),
    }
    (REPORTS_DIR / f"{args.report_name}_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    preds = splits["test"].assign(
        pred=proba.argmax(axis=1), **{f"p_{name}": proba[:, i] for i, name in enumerate(LABELS)}
    )
    preds.to_parquet(REPORTS_DIR / f"{args.report_name}_test_predictions.parquet", index=False)

    try:
        import mlflow

        if mlflow.active_run() is None:
            mlflow.start_run(run_id=_last_run_id(mlflow, run_name))
        mlflow.log_metrics(flat(test_metrics, "test_"))
        mlflow.log_artifact(str(REPORTS_DIR / f"{args.report_name}_metrics.json"))
        mlflow.end_run()
    except Exception as exc:  # noqa: BLE001 - tracking must never lose a finished training run
        print(f"mlflow logging skipped: {exc}")
    assert np.isfinite(proba).all()


def _last_run_id(mlflow, run_name: str) -> str | None:
    runs = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{run_name}'", max_results=1)
    return None if runs.empty else runs.iloc[0]["run_id"]


if __name__ == "__main__":
    main()
