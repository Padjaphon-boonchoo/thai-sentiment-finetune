"""Thin MLflow wrapper: runs are logged to ./mlflow.db when mlflow is installed, skipped otherwise."""

import contextlib
import os

from thai_sentiment.config import ROOT


@contextlib.contextmanager
def run(name: str, params: dict):
    try:
        import mlflow
    except ImportError:
        yield None
        return
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("wisesight-sentiment")
    with mlflow.start_run(run_name=name) as active:
        mlflow.log_params(params)
        yield mlflow
        del active
