import os

import pytest

# Tests use the small baseline model shipped in the repo, never the large ONNX model.
os.environ["MODEL_BACKEND"] = "baseline"


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from thai_sentiment.api import app

    with TestClient(app) as c:
        yield c
