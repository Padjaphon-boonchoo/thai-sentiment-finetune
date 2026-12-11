import pandas as pd

from thai_sentiment import data


def test_load_splits_removes_leakage_and_duplicates(monkeypatch):
    frames = {
        "train": pd.DataFrame({"text": ["a", "a", "b", "c"], "label": [0, 0, 1, 2]}),
        "validation": pd.DataFrame({"text": ["b"], "label": [1]}),
        "test": pd.DataFrame({"text": ["c", "d"], "label": [2, 3]}),
    }
    monkeypatch.setattr(data, "load_split", lambda split: frames[split].copy())
    splits = data.load_splits()
    assert splits["train"]["text"].tolist() == ["a"]
    assert len(splits["test"]) == 2
