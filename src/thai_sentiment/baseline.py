"""Baseline: PyThaiNLP word tokens -> TF-IDF (1-2 grams) -> class-balanced logistic regression.

C is picked on the validation split; the chosen model is scored once on test.
"""

import argparse
import json
import time

import joblib
import numpy as np
from pythainlp.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from thai_sentiment import tracking
from thai_sentiment.config import BASELINE_PATH, LABELS, REPORTS_DIR
from thai_sentiment.data import load_splits
from thai_sentiment.metrics import flat, score
from thai_sentiment.preprocess import clean


def tokenize(text: str) -> list[str]:
    return [t for t in word_tokenize(clean(text), engine="newmm", keep_whitespace=False) if t.strip()]


def build(c: float) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=tokenize,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0, 8.0])
    args = parser.parse_args()

    splits = load_splits()
    train, val, test = splits["train"], splits["validation"], splits["test"]

    best_c, best_f1, best_model = None, -1.0, None
    for c in args.c:
        model = build(c).fit(train["text"], train["label"])
        f1 = score(val["label"], model.predict(val["text"]))["macro_f1"]
        print(f"C={c:<5} val macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_c, best_f1, best_model = c, f1, model

    start = time.perf_counter()
    proba = best_model.predict_proba(test["text"])
    ms_per_text = (time.perf_counter() - start) / len(test) * 1000
    test_metrics = score(test["label"], proba.argmax(axis=1))
    print(f"best C={best_c}: test macro-F1={test_metrics['macro_f1']:.4f} accuracy={test_metrics['accuracy']:.4f}")

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BASELINE_PATH, compress=3)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "model": "tfidf-logreg",
        "params": {"C": best_c},
        "val_macro_f1": best_f1,
        "test": test_metrics,
        "ms_per_text_cpu": round(ms_per_text, 3),
    }
    (REPORTS_DIR / "baseline_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    preds = test.assign(pred=proba.argmax(axis=1), **{f"p_{name}": proba[:, i] for i, name in enumerate(LABELS)})
    preds.to_parquet(REPORTS_DIR / "baseline_test_predictions.parquet", index=False)

    with tracking.run("tfidf-logreg", {"C": best_c, "ngram_range": "1-2", "tokenizer": "newmm"}) as mlflow:
        if mlflow:
            mlflow.log_metrics({"val_macro_f1": best_f1, **flat(test_metrics, "test_")})
            mlflow.log_artifact(str(REPORTS_DIR / "baseline_metrics.json"))
    assert np.isfinite(proba).all()


if __name__ == "__main__":
    main()
