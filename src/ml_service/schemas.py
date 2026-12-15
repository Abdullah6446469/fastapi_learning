"""Strict Pydantic v2 request/response schemas and metadata models."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Single feature-vector inference payload."""

    features: list[float] = Field(
        ...,
        min_length=64,
        max_length=64,
        description="64-dimensional flattened 8x8 pixel intensity vector.",
    )
    top_k: int = Field(default=3, ge=1, le=10, description="Number of top classes to return.")

    @field_validator("features")
    @classmethod
    def validate_finite(cls, values: list[float]) -> list[float]:
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                raise ValueError(f"Feature at index {idx} must be finite, got {val!r}")
        return values


class BatchPredictRequest(BaseModel):
    """Explicit batch inference payload."""

    items: list[PredictRequest] = Field(..., min_length=1, max_length=128)


class ClassProbability(BaseModel):
    """Predicted class label and calibrated softmax probability."""

    label: int
    probability: float


class PredictResponse(BaseModel):
    """Inference result with top-k distribution and batch execution telemetry."""

    request_id: str
    predicted_class: int
    confidence: float
    top_k: list[ClassProbability]
    batch_size_executed: int
    inference_ms: float


class BatchPredictResponse(BaseModel):
    """Response wrapper for explicit batch predictions."""

    request_id: str
    results: list[PredictResponse]
    total_inference_ms: float


class HealthResponse(BaseModel):
    """Health/readiness status payload."""

    status: str
    model_loaded: bool
    model_sha256: str | None = None
    queue_depth: int = 0
