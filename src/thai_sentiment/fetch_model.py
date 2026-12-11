"""Download the fine-tuned int8 ONNX model from the GitHub release into models/onnx/.

The model (89 MB zipped) is too large for the git repo, so it is attached to a release.
The SHA-256 check guarantees you get exactly the model the README numbers describe.
"""

import argparse
import hashlib
import io
import zipfile

import requests

from thai_sentiment.config import ONNX_DIR

RELEASE_URL = (
    "https://github.com/Padjaphon-boonchoo/thai-sentiment-finetune/releases/download/v0.1.0/wangchanberta-onnx-int8.zip"
)
SHA256 = "b491ce733567ac314083bd63035458cc13b0b21230e7774713b3205e056e4728"
FILES = ("model.onnx", "tokenizer.json", "labels.json")


def fetch(force: bool = False) -> None:
    if all((ONNX_DIR / f).exists() for f in FILES) and not force:
        print(f"{ONNX_DIR} already has the model (use --force to download again)")
        return
    print(f"downloading {RELEASE_URL}")
    resp = requests.get(RELEASE_URL, timeout=300)
    resp.raise_for_status()
    digest = hashlib.sha256(resp.content).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch: expected {SHA256}, got {digest}")
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in FILES:
            (ONNX_DIR / name).write_bytes(zf.read(name))
    print(f"saved {', '.join(FILES)} to {ONNX_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    fetch(parser.parse_args().force)


if __name__ == "__main__":
    main()
