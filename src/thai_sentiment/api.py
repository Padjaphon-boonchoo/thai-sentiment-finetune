"""FastAPI service: Thai sentiment for one text or a batch.

Run: uv run uvicorn thai_sentiment.api:app --reload
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from thai_sentiment.config import LABEL_NAMES_TH
from thai_sentiment.predictor import Predictor, load_predictor

MAX_BATCH = 64
MAX_CHARS = 2000

state: dict[str, Predictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = load_predictor()
    yield
    state.clear()


app = FastAPI(
    title="Thai Sentiment API",
    description="Positive / neutral / negative / question classifier for Thai social-media text.",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    texts: list[str] = Field(
        min_length=1,
        max_length=MAX_BATCH,
        examples=[["ร้านนี้อร่อยมาก บริการดีสุดๆ", "รอคิวนานมาก ไม่ประทับใจเลย", "สาขานี้เปิดกี่โมงคะ"]],
    )


class Prediction(BaseModel):
    text: str
    label: str
    label_th: str
    confidence: float
    scores: dict[str, float]


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]
    ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": state["predictor"].name}


@app.get("/model")
def model_info() -> dict:
    predictor = state["predictor"]
    return {"name": predictor.name, "labels": list(predictor.labels), "max_batch": MAX_BATCH, "max_chars": MAX_CHARS}


@app.post("/predict")
def predict(request: PredictRequest) -> PredictResponse:
    predictor = state["predictor"]
    texts = [t[:MAX_CHARS] for t in request.texts]
    start = time.perf_counter()
    proba = predictor.predict_proba(texts)
    ms = (time.perf_counter() - start) * 1000
    predictions = []
    for text, row in zip(request.texts, proba, strict=True):
        best = int(row.argmax())
        label = predictor.labels[best]
        predictions.append(
            Prediction(
                text=text,
                label=label,
                label_th=LABEL_NAMES_TH[label],
                confidence=round(float(row[best]), 4),
                scores={name: round(float(p), 4) for name, p in zip(predictor.labels, row, strict=True)},
            )
        )
    return PredictResponse(model=predictor.name, predictions=predictions, ms=round(ms, 2))
