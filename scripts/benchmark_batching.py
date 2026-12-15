"""Benchmark single-item vs concurrent micro-batched throughput on FastAPI ASGI."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
from sklearn.datasets import load_digits

from ml_service.app import create_app
from ml_service.config import Settings
from ml_service.train import train_and_export


async def run_benchmark(n_requests: int = 200, concurrency: int = 16) -> dict[str, object]:
    model_path = Path("artifacts/digits_mlp.onnx")
    meta_path = Path("artifacts/model_metadata.json")
    if not model_path.is_file():
        train_and_export(model_path=model_path, metadata_path=meta_path)

    digits = load_digits()
    payloads = [
        {"features": digits.data[i % len(digits.data)].tolist(), "top_k": 3}
        for i in range(n_requests)
    ]

    app = create_app(
        Settings(model_path=model_path, metadata_path=meta_path, max_batch_size=16, max_wait_ms=5.0)
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://bench") as client:
            # Sequential baseline
            seq_latencies: list[float] = []
            t0 = time.perf_counter()
            for payload in payloads[:50]:
                s0 = time.perf_counter()
                r = await client.post("/v1/predict", json=payload)
                r.raise_for_status()
                seq_latencies.append((time.perf_counter() - s0) * 1000.0)
            seq_total_s = time.perf_counter() - t0

            # Concurrent micro-batched load
            sem = asyncio.Semaphore(concurrency)
            conc_latencies: list[float] = []
            batch_sizes: list[int] = []

            async def _one(p: dict[str, object]) -> None:
                async with sem:
                    c0 = time.perf_counter()
                    r = await client.post("/v1/predict", json=p)
                    r.raise_for_status()
                    conc_latencies.append((time.perf_counter() - c0) * 1000.0)
                    batch_sizes.append(r.json()["batch_size_executed"])

            t1 = time.perf_counter()
            await asyncio.gather(*[_one(p) for p in payloads])
            conc_total_s = time.perf_counter() - t1

    return {
        "sequential_50_req_rps": round(50 / seq_total_s, 1),
        "sequential_p50_ms": round(float(np.percentile(seq_latencies, 50)), 2),
        "sequential_p95_ms": round(float(np.percentile(seq_latencies, 95)), 2),
        "concurrent_200_req_rps": round(n_requests / conc_total_s, 1),
        "concurrent_p50_ms": round(float(np.percentile(conc_latencies, 50)), 2),
        "concurrent_p95_ms": round(float(np.percentile(conc_latencies, 95)), 2),
        "mean_executed_batch_size": round(float(np.mean(batch_sizes)), 2),
        "max_executed_batch_size": int(max(batch_sizes)),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_benchmark()), indent=2))
