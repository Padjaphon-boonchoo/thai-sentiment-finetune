"""Download the Wisesight Sentiment splits as parquet and load them as DataFrames."""

import argparse

import pandas as pd
import requests

from thai_sentiment.config import DATA_DIR, DATASET_ID, LABELS, PARQUET_URL, SPLITS


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = DATA_DIR / f"{split}.parquet"
        if path.exists() and not force:
            continue
        url = PARQUET_URL.format(dataset=DATASET_ID, split=split)
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        print(f"saved {path.relative_to(DATA_DIR.parent)} ({len(resp.content) / 1e6:.1f} MB)")


def load_split(split: str) -> pd.DataFrame:
    """Return columns `text` (str) and `label` (int index into LABELS)."""
    path = DATA_DIR / f"{split}.parquet"
    if not path.exists():
        download()
    df = pd.read_parquet(path)
    df = df.rename(columns={"texts": "text", "category": "label"})[["text", "label"]]
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)
    assert df["label"].between(0, len(LABELS) - 1).all()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download again even if files exist")
    args = parser.parse_args()
    download(force=args.force)
    for split in SPLITS:
        df = load_split(split)
        counts = df["label"].map(dict(enumerate(LABELS))).value_counts().reindex(LABELS)
        print(f"{split:<10} {len(df):>6} rows  " + "  ".join(f"{k}={v}" for k, v in counts.items()))


def load_splits() -> dict[str, pd.DataFrame]:
    """All three splits, with train de-duplicated and stripped of any text that also appears in validation/test."""
    splits = {s: load_split(s) for s in SPLITS}
    held_out = set(splits["validation"]["text"]) | set(splits["test"]["text"])
    train = splits["train"].drop_duplicates("text")
    splits["train"] = train[~train["text"].isin(held_out)].reset_index(drop=True)
    return splits


if __name__ == "__main__":
    main()
