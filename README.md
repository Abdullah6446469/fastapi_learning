# FastAPI ONNX Inference Microservice

[![FastAPI ML Service CI](https://github.com/Abdullah6446469/fastapi_learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah6446469/fastapi_learning/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Async FastAPI + ONNX Runtime inference service featuring **adaptive request micro-batching**, embedded preprocessing to eliminate training-serving skew, strict Pydantic v2 validation, Prometheus `/metrics`, Docker packaging, and automated CI.

## Architecture

```text
POST /v1/predict ──▶ Pydantic v2 Validator (finite 64-dim vector)
                         │
                         ▼
                  asyncio.Queue (bounded backpressure -> HTTP 503)
                         │
                         ▼ (coalesces up to max_batch_size or max_wait_ms)
              AdaptiveMicroBatcher ──▶ onnxruntime.InferenceSession (CPU)
                         │
                         ▼
                  Softmax + Top-K + Batch Telemetry + /metrics
```

## Key Engineering Highlights

- **Zero Training-Serving Skew (`src/ml_service/train.py`)**: `DigitsInferenceModule` registers feature mean/scale buffers inside the PyTorch computation graph prior to ONNX export and verifies numerical parity against ONNX Runtime (`max_abs_diff = 0.0`).
- **Adaptive Async Micro-Batching (`src/ml_service/batching.py`)**: Background worker groups concurrent `/v1/predict` requests within a configurable `max_wait_ms` window into vectorized ONNX batches while keeping the ASGI event loop unblocked via `asyncio.to_thread`.
- **Resilient Input Validation (`src/ml_service/app.py`)**: Rejects wrong-length vectors and non-finite (`NaN` / `Inf`) inputs with sanitized HTTP `422` JSON responses.
- **Production Operations**: `/healthz`, `/readyz` (`503` when model unloaded), `/v1/model`, `/v1/predict`, `/v1/predict/batch`, `X-Request-ID` / `X-Process-Time-Ms` middleware, and Prometheus `/metrics`.

## Observed Results (`sklearn.datasets.load_digits`)

- **Model Quality (`seed=42`, `epochs=35`, `1437` train / `360` test)**:
  - Test Accuracy: **`98.06%`** (`0.9806`)
  - Test Macro-F1: **`0.9804`**
  - PyTorch vs. ONNX Runtime Max Abs Diff: **`0.0`**
- **Micro-Batching Benchmark (`scripts/benchmark_batching.py`)**:
  - Sequential single-request baseline (`50` requests): **`360.8 req/s`** (`p50 = 1.94 ms`, `p95 = 3.55 ms`)
  - Concurrent load (`200` requests, `concurrency = 16`, `max_batch_size = 16`, `max_wait_ms = 5.0`): **`647.9 req/s`** (**1.80× throughput**), mean batch size **`15.68`**, max batch size **`16`**

## Quickstart

The serving runtime needs only `onnxruntime`; PyTorch is required solely for training/export (`train` extra).

```bash
# Serve the committed ONNX artifact (lightweight runtime install)
pip install -e .
uvicorn ml_service.app:app --host 0.0.0.0 --port 8000

# Optional: retrain the PyTorch MLP, verify ONNX parity, and re-export artifacts
pip install -e ".[train]"
python -m ml_service.train

# Run concurrency & throughput benchmark
python scripts/benchmark_batching.py
```

## Testing & Docker

```bash
pip install -e ".[dev,train]"
ruff check src tests scripts
pytest -v

# Slim runtime image (no PyTorch): ships the pre-built ONNX artifact
docker build -t ml-inference-service .
docker run --rm -p 8000:8000 ml-inference-service
```
