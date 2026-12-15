"""Thread-safe lightweight metrics collector rendering Prometheus text exposition."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class MetricsRegistry:
    """Tracks request throughput, queue saturation, batch sizes, and latency."""

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    requests_total: int = 0
    errors_total: int = 0
    batches_executed_total: int = 0
    items_processed_total: int = 0
    queue_rejected_total: int = 0
    inference_latency_ms_sum: float = 0.0
    inference_latency_ms_count: int = 0
    max_observed_batch_size: int = 0

    def record_batch(self, batch_size: int, latency_ms: float) -> None:
        with self._lock:
            self.batches_executed_total += 1
            self.items_processed_total += batch_size
            self.inference_latency_ms_sum += latency_ms
            self.inference_latency_ms_count += 1
            if batch_size > self.max_observed_batch_size:
                self.max_observed_batch_size = batch_size

    def record_request(self) -> None:
        with self._lock:
            self.requests_total += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def record_rejected(self) -> None:
        with self._lock:
            self.queue_rejected_total += 1

    def render_prometheus(self, current_queue_depth: int) -> str:
        with self._lock:
            avg_batch = (
                self.items_processed_total / self.batches_executed_total
                if self.batches_executed_total > 0
                else 0.0
            )
            lines = [
                "# HELP ml_service_requests_total Total inference requests received",
                "# TYPE ml_service_requests_total counter",
                f"ml_service_requests_total {self.requests_total}",
                "# HELP ml_service_errors_total Total failed inference requests",
                "# TYPE ml_service_errors_total counter",
                f"ml_service_errors_total {self.errors_total}",
                "# HELP ml_service_queue_rejected_total Requests rejected due to full batch queue",
                "# TYPE ml_service_queue_rejected_total counter",
                f"ml_service_queue_rejected_total {self.queue_rejected_total}",
                "# HELP ml_service_batches_executed_total Total ONNX micro-batches executed",
                "# TYPE ml_service_batches_executed_total counter",
                f"ml_service_batches_executed_total {self.batches_executed_total}",
                "# HELP ml_service_items_processed_total Total feature vectors evaluated",
                "# TYPE ml_service_items_processed_total counter",
                f"ml_service_items_processed_total {self.items_processed_total}",
                "# HELP ml_service_avg_batch_size Mean items per executed micro-batch",
                "# TYPE ml_service_avg_batch_size gauge",
                f"ml_service_avg_batch_size {avg_batch:.4f}",
                "# HELP ml_service_queue_depth Current pending items in micro-batch queue",
                "# TYPE ml_service_queue_depth gauge",
                f"ml_service_queue_depth {current_queue_depth}",
                "# HELP ml_service_inference_latency_ms_sum Sum of batch inference latency in ms",
                "# TYPE ml_service_inference_latency_ms_sum counter",
                f"ml_service_inference_latency_ms_sum {self.inference_latency_ms_sum:.4f}",
                "# HELP ml_service_inference_latency_ms_count Number of timed batch executions",
                "# TYPE ml_service_inference_latency_ms_count counter",
                f"ml_service_inference_latency_ms_count {self.inference_latency_ms_count}",
            ]
        return "\n".join(lines) + "\n"
