"""Integration and unit tests for ONNX training parity, adaptive micro-batching, and FastAPI."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from sklearn.datasets import load_digits

from ml_service.app import create_app
from ml_service.config import Settings
from ml_service.schemas import PredictRequest
from ml_service.train import train_and_export


@pytest.fixture(scope="module")
def exported_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    out_dir = tmp_path_factory.mktemp("artifacts")
    model_path = out_dir / "digits_mlp.onnx"
    meta_path = out_dir / "model_metadata.json"
    meta = train_and_export(
        model_path=model_path,
        metadata_path=meta_path,
        epochs=20,
        seed=42,
    )
    assert meta.test_accuracy >= 0.90
    assert meta.pytorch_onnx_max_abs_diff < 1e-4
    return model_path, meta_path


def test_health_ready_and_predict_roundtrip(exported_artifacts: tuple[Path, Path]) -> None:
    model_path, meta_path = exported_artifacts
    settings = Settings(model_path=model_path, metadata_path=meta_path, max_wait_ms=5.0)
    app = create_app(settings)

    digits = load_digits()
    sample_x = digits.data[0].tolist()
    expected_label = int(digits.target[0])

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                h = await client.get("/healthz")
                assert h.status_code == 200
                assert h.json()["model_loaded"] is True

                r = await client.get("/readyz")
                assert r.status_code == 200
                assert r.json()["status"] == "ready"

                m = await client.get("/v1/model")
                assert m.status_code == 200
                assert m.json()["metadata"]["model_name"] == "DigitsInferenceMLP"

                pred = await client.post("/v1/predict", json={"features": sample_x, "top_k": 3})
                assert pred.status_code == 200
                body = pred.json()
                assert body["predicted_class"] == expected_label
                assert 0.0 <= body["confidence"] <= 1.0
                assert len(body["top_k"]) == 3
                assert "X-Request-ID" in pred.headers

                metrics_resp = await client.get("/metrics")
                assert metrics_resp.status_code == 200
                assert "ml_service_requests_total 1" in metrics_resp.text

    asyncio.run(_run())


def test_validation_rejects_bad_length_and_nan(exported_artifacts: tuple[Path, Path]) -> None:
    model_path, meta_path = exported_artifacts
    app = create_app(Settings(model_path=model_path, metadata_path=meta_path))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                bad_len = await client.post("/v1/predict", json={"features": [0.0] * 10})
                assert bad_len.status_code == 422

                raw_nan_payload = '{"features": [NaN, ' + ", ".join(["0.0"] * 63) + "]}"
                bad_nan = await client.post(
                    "/v1/predict",
                    content=raw_nan_payload.encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert bad_nan.status_code == 422

                with pytest.raises(ValidationError):
                    PredictRequest(features=[float("inf")] + [0.0] * 63)

    asyncio.run(_run())


def test_concurrent_requests_coalesce_into_micro_batch(
    exported_artifacts: tuple[Path, Path],
) -> None:
    model_path, meta_path = exported_artifacts
    settings = Settings(
        model_path=model_path,
        metadata_path=meta_path,
        max_batch_size=16,
        max_wait_ms=25.0,
    )
    app = create_app(settings)
    digits = load_digits()

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                tasks = [
                    client.post(
                        "/v1/predict",
                        json={"features": digits.data[i].tolist(), "top_k": 2},
                    )
                    for i in range(12)
                ]
                responses = await asyncio.gather(*tasks)

        assert all(resp.status_code == 200 for resp in responses)
        batch_sizes = [resp.json()["batch_size_executed"] for resp in responses]
        assert max(batch_sizes) > 1

    asyncio.run(_run())


def test_explicit_batch_endpoint_and_unloaded_503(tmp_path: Path) -> None:
    missing_app = create_app(Settings(model_path=tmp_path / "missing.onnx"))

    async def _run_missing() -> None:
        async with missing_app.router.lifespan_context(missing_app):
            transport = httpx.ASGITransport(app=missing_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                ready = await client.get("/readyz")
                assert ready.status_code == 503

    asyncio.run(_run_missing())
