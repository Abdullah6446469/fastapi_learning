"""Deterministic PyTorch MLP training and ONNX export with parity verification."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


class DigitsInferenceModule(nn.Module):
    """Feedforward classifier with embedded standardization layer for skew-free ONNX export."""

    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        input_dim: int = 64,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (x - self.mean) / self.scale
        return self.net(normalized)


@dataclass(frozen=True)
class ModelArtifactsMetadata:
    """Recorded evaluation and export parity metrics for the serialized ONNX model."""

    model_name: str
    dataset: str
    feature_dim: int
    num_classes: int
    train_samples: int
    test_samples: int
    epochs: int
    seed: int
    test_accuracy: float
    test_macro_f1: float
    pytorch_onnx_max_abs_diff: float
    model_sha256: str
    created_at_utc: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_and_export(
    model_path: str | Path = "artifacts/digits_mlp.onnx",
    metadata_path: str | Path = "artifacts/model_metadata.json",
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> ModelArtifactsMetadata:
    """Train on sklearn digits dataset, verify PyTorch/ONNX parity, and export artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    digits = load_digits()
    x_all = digits.data.astype(np.float32)
    y_all = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
    )

    mean = x_train.mean(axis=0)
    scale = np.where(x_train.std(axis=0) > 1e-6, x_train.std(axis=0), 1.0).astype(np.float32)

    model = DigitsInferenceModule(mean=mean, scale=scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(x_test)).numpy()

    y_pred = np.argmax(torch_logits, axis=1)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))

    model_out = Path(model_path)
    meta_out = Path(metadata_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.from_numpy(x_test[:4])
    export_kwargs: dict[str, object] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy_input, str(model_out), **export_kwargs)  # type: ignore[arg-type]

    onnx_model = onnx.load(str(model_out))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(model_out), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logits"], {"features": x_test})[0]
    max_diff = float(np.max(np.abs(torch_logits - ort_logits)))
    if max_diff > 1e-4:
        raise RuntimeError(f"PyTorch/ONNX output divergence exceeded tolerance: {max_diff}")

    meta = ModelArtifactsMetadata(
        model_name="DigitsInferenceMLP",
        dataset="sklearn.datasets.load_digits",
        feature_dim=int(x_train.shape[1]),
        num_classes=10,
        train_samples=int(len(x_train)),
        test_samples=int(len(x_test)),
        epochs=epochs,
        seed=seed,
        test_accuracy=round(test_acc, 4),
        test_macro_f1=round(test_f1, 4),
        pytorch_onnx_max_abs_diff=max_diff,
        model_sha256=_sha256_file(model_out),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    meta_out.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    summary = train_and_export()
    print(json.dumps(asdict(summary), indent=2))
