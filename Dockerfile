# syntax=docker/dockerfile:1
# Serves the committed baseline by default. To serve the fine-tuned model, mount its
# ONNX folder: docker run -v "$PWD/models/onnx:/app/models/onnx:ro" ...
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer. No `train` extra: no torch.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

COPY src ./src
COPY models/baseline.joblib ./models/baseline.joblib
RUN uv sync --locked

RUN useradd --create-home appuser
USER appuser

ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "/app/.venv/bin/uvicorn thai_sentiment.api:app --host 0.0.0.0 --port ${PORT}"]
