"""Typed runtime configuration via pydantic-settings."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service configuration loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_prefix="ML_SERVICE_", extra="ignore")

    app_name: str = "ONNX ML Inference Service"
    model_path: Path = Path("artifacts/digits_mlp.onnx")
    metadata_path: Path = Path("artifacts/model_metadata.json")
    feature_dim: int = 64
    num_classes: int = 10
    max_batch_size: int = 16
    max_wait_ms: float = 10.0
    max_queue_size: int = 256
    onnx_intra_op_threads: int = 1
    log_level: str = "INFO"
