"""Unit smoke tests for the 1D CNN model, embeddings, and 1D Grad-CAM/saliency."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import config
from src.cnn_model import (
    build_1d_cnn,
    compute_balanced_class_weights,
    compute_gradcam_or_saliency_1d,
    extract_embeddings,
    plot_training_curves,
    train_1d_cnn,
)


def _synthetic_lightcurves(n_samples: int = 12, length: int = 201, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create tiny synthetic arrays for unit shape and API smoke tests only."""
    rng = np.random.default_rng(seed)
    X = 1.0 + 0.005 * rng.standard_normal((n_samples, length, 1)).astype(np.float32)
    X[:, 95:106, 0] -= 0.02
    y = np.array([i % 3 for i in range(n_samples)], dtype=int)
    return X, y


def test_cnn_output_and_embedding_shapes() -> None:
    """Verify (N, 3) softmax probabilities summing to 1.0 and (N, 64) embeddings."""
    X, _ = _synthetic_lightcurves(n_samples=12, length=201)
    model = build_1d_cnn(input_length=201, num_classes=3, seed=42)

    probs = model.predict(X, batch_size=4, verbose=0)
    assert probs.shape == (12, 3)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    embeddings = extract_embeddings(model, X, batch_size=4)
    assert embeddings.shape == (12, 64)
    assert np.all(np.isfinite(embeddings))


def test_balanced_class_weights() -> None:
    """Verify minority class receives a higher balanced weight than majority class."""
    y = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=int)
    weights = compute_balanced_class_weights(y)
    assert set(weights.keys()) == {0, 1, 2}
    assert weights[0] > weights[1] > weights[2]


def test_train_1d_cnn_and_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify training loop, .keras persistence, and 300-DPI training-curve plotting."""
    X_train, y_train = _synthetic_lightcurves(n_samples=12, length=201, seed=42)
    X_val, y_val = _synthetic_lightcurves(n_samples=6, length=201, seed=99)
    model_path = tmp_path / "cnn_smoke.keras"

    model, history = train_1d_cnn(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=2,
        batch_size=4,
        seed=42,
        model_path=model_path,
    )
    assert model_path.exists()
    assert "loss" in history and "val_loss" in history
    assert len(history["loss"]) >= 1

    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)
    png_path, pdf_path = plot_training_curves(history, stem="smoke_curves")
    assert png_path.exists()
    assert pdf_path.exists()


def test_gradcam_or_saliency_shape_and_fallback() -> None:
    """Verify 1D Grad-CAM / saliency returns shape (201,) in [0, 1] and handles fallback."""
    X, _ = _synthetic_lightcurves(n_samples=12, length=201)
    model = build_1d_cnn(input_length=201, num_classes=3, seed=42)

    heatmap, method = compute_gradcam_or_saliency_1d(model, X[0, :, 0], target_class=0)
    assert heatmap.shape == (201,)
    assert np.all(np.isfinite(heatmap))
    assert float(np.min(heatmap)) >= 0.0
    assert float(np.max(heatmap)) <= 1.0
    assert method in {"gradcam", "saliency_fallback"}

    fallback_map, fallback_method = compute_gradcam_or_saliency_1d(
        model, X[0], target_class=0, conv_layer_name="nonexistent_conv"
    )
    assert fallback_method == "saliency_fallback"
    assert fallback_map.shape == (201,)
    assert float(np.min(fallback_map)) >= 0.0
    assert float(np.max(fallback_map)) <= 1.0
