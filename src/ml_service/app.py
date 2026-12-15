"""FastAPI application factory, lifecycle management, and HTTP endpoints."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from ml_service.batching import AdaptiveMicroBatcher, QueueFullError
from ml_service.config import Settings
from ml_service.metrics import MetricsRegistry
from ml_service.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ClassProbability,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("ml_service")


@dataclass
class ServiceState:
    """Runtime container holding ONNX session, micro-batcher, and metrics."""

    settings: Settings
    metrics: MetricsRegistry
    session: ort.InferenceSession | None = None
    batcher: AdaptiveMicroBatcher | None = None
    metadata: dict[str, Any] | None = None


def _top_k_classes(probs: np.ndarray, k: int) -> tuple[int, float, list[ClassProbability]]:
    sorted_indices = np.argsort(probs)[::-1][:k]
    top_items = [
        ClassProbability(label=int(idx), probability=round(float(probs[idx]), 6))
        for idx in sorted_indices
    ]
    return top_items[0].label, top_items[0].probability, top_items


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI inference service."""
    cfg = settings or Settings()
    metrics = MetricsRegistry()
    state = ServiceState(settings=cfg, metrics=metrics)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = cfg.onnx_intra_op_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if cfg.model_path.is_file():
            session = ort.InferenceSession(
                str(cfg.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            # Warm up execution provider on a zero vector
            warmup = np.zeros((1, cfg.feature_dim), dtype=np.float32)
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            session.run([output_name], {input_name: warmup})

            state.session = session
            state.batcher = AdaptiveMicroBatcher(
                session=session,
                metrics=metrics,
                max_batch_size=cfg.max_batch_size,
                max_wait_ms=cfg.max_wait_ms,
                max_queue_size=cfg.max_queue_size,
            )
            state.batcher.start()

            if cfg.metadata_path.is_file():
                state.metadata = json.loads(cfg.metadata_path.read_text(encoding="utf-8"))

        yield

        if state.batcher is not None:
            await state.batcher.stop()

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Async FastAPI + ONNX Runtime inference service with adaptive micro-batching.",
        lifespan=lifespan,
    )
    app.state.service = state

    @app.exception_handler(RequestValidationError)
    async def safe_validation_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Sanitize non-finite float inputs (NaN/Inf) so JSON serialization returns 422 cleanly.
        sanitized = json.loads(json.dumps(exc.errors(), default=str))
        for err in sanitized:
            inp = err.get("input")
            if isinstance(inp, list):
                err["input"] = [
                    str(v) if isinstance(v, float) and not np.isfinite(v) else v for v in inp
                ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": sanitized},
        )

    @app.middleware("http")
    async def request_telemetry_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        return response

    @app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    async def healthz() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=state.session is not None,
            model_sha256=(state.metadata or {}).get("model_sha256"),
            queue_depth=state.batcher.queue_depth if state.batcher else 0,
        )

    @app.get("/readyz", response_model=HealthResponse, tags=["ops"])
    async def readyz() -> HealthResponse:
        if state.session is None or state.batcher is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ONNX model artifact not loaded",
            )
        return HealthResponse(
            status="ready",
            model_loaded=True,
            model_sha256=(state.metadata or {}).get("model_sha256"),
            queue_depth=state.batcher.queue_depth,
        )

    @app.get("/v1/model", tags=["model"])
    async def model_info() -> dict[str, Any]:
        if state.session is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        return {
            "loaded": True,
            "model_path": str(cfg.model_path),
            "micro_batching": {
                "max_batch_size": cfg.max_batch_size,
                "max_wait_ms": cfg.max_wait_ms,
                "max_queue_size": cfg.max_queue_size,
            },
            "metadata": state.metadata or {},
        }

    @app.post("/v1/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        metrics.record_request()
        if state.batcher is None:
            metrics.record_error()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        try:
            probs, batch_size_exec, infer_ms = await state.batcher.predict_one(payload.features)
        except QueueFullError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        pred_cls, conf, top_items = _top_k_classes(probs, payload.top_k)
        return PredictResponse(
            request_id=request.state.request_id,
            predicted_class=pred_cls,
            confidence=conf,
            top_k=top_items,
            batch_size_executed=batch_size_exec,
            inference_ms=round(infer_ms, 4),
        )

    @app.post("/v1/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    async def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        metrics.record_request()
        if state.batcher is None:
            metrics.record_error()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        vectors = [item.features for item in payload.items]
        probs_batch, infer_ms = await state.batcher.predict_batch(vectors)
        results: list[PredictResponse] = []
        for idx, item in enumerate(payload.items):
            pred_cls, conf, top_items = _top_k_classes(probs_batch[idx], item.top_k)
            results.append(
                PredictResponse(
                    request_id=f"{request.state.request_id}:{idx}",
                    predicted_class=pred_cls,
                    confidence=conf,
                    top_k=top_items,
                    batch_size_executed=len(vectors),
                    inference_ms=round(infer_ms, 4),
                )
            )
        return BatchPredictResponse(
            request_id=request.state.request_id,
            results=results,
            total_inference_ms=round(infer_ms, 4),
        )

    @app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
    async def prometheus_metrics() -> str:
        depth = state.batcher.queue_depth if state.batcher else 0
        return metrics.render_prometheus(depth)

    return app


app = create_app()
