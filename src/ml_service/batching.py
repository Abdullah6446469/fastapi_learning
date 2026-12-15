"""Async adaptive micro-batcher for ONNX Runtime inference."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from ml_service.metrics import MetricsRegistry


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


@dataclass
class _PendingRequest:
    features: list[float]
    future: asyncio.Future[tuple[np.ndarray, int, float]]


class QueueFullError(RuntimeError):
    """Raised when the micro-batch queue reaches configured capacity."""


class AdaptiveMicroBatcher:
    """Coalesces concurrent single predictions into vectorized ONNX Runtime batches."""

    def __init__(
        self,
        session: ort.InferenceSession,
        metrics: MetricsRegistry,
        max_batch_size: int = 16,
        max_wait_ms: float = 10.0,
        max_queue_size: int = 256,
    ) -> None:
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._output_name = session.get_outputs()[0].name
        self._metrics = metrics
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._queue: asyncio.Queue[_PendingRequest] = asyncio.Queue(maxsize=max_queue_size)
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._worker_task = asyncio.create_task(self._batch_loop(), name="onnx-micro-batcher")

    async def stop(self) -> None:
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    def _run_onnx(self, batch_array: np.ndarray) -> np.ndarray:
        logits = self._session.run([self._output_name], {self._input_name: batch_array})[0]
        return _softmax(logits)

    async def predict_one(self, features: list[float]) -> tuple[np.ndarray, int, float]:
        """Enqueue one feature vector and await its micro-batched probability vector."""
        if not self._running:
            raise RuntimeError("Micro-batcher is not running")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[np.ndarray, int, float]] = loop.create_future()
        item = _PendingRequest(features=features, future=future)
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            self._metrics.record_rejected()
            raise QueueFullError("Inference queue is saturated") from exc
        return await future

    async def predict_batch(self, batch_features: list[list[float]]) -> tuple[np.ndarray, float]:
        """Run an explicit batch directly in a worker thread without waiting."""
        arr = np.asarray(batch_features, dtype=np.float32)
        t0 = time.perf_counter()
        probs = await asyncio.to_thread(self._run_onnx, arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics.record_batch(len(batch_features), elapsed_ms)
        return probs, elapsed_ms

    async def _batch_loop(self) -> None:
        while self._running:
            try:
                first = await self._queue.get()
            except asyncio.CancelledError:
                break

            batch = [first]
            deadline = time.perf_counter() + self._max_wait_s

            while len(batch) < self._max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break
                except asyncio.CancelledError:
                    break

            arr = np.asarray([req.features for req in batch], dtype=np.float32)
            t0 = time.perf_counter()
            try:
                probs = await asyncio.to_thread(self._run_onnx, arr)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._metrics.record_batch(len(batch), elapsed_ms)
                for idx, req in enumerate(batch):
                    if not req.future.done():
                        req.future.set_result((probs[idx], len(batch), elapsed_ms))
            except Exception as exc:  # pragma: no cover - defensive future propagation
                self._metrics.record_error()
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
