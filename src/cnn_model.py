"""1D Convolutional Neural Network for phase-folded light curves and 1D XAI."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

import config
from src.plotting import configure_plot_style, save_figure

logger = logging.getLogger(__name__)


def _ensure_3d(X: np.ndarray) -> np.ndarray:
    """Ensure light-curve array has shape (N, input_length, 1)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Expected 2D or 3D light-curve array, got shape {arr.shape}")


def _ensure_single_sample_3d(x_sample: np.ndarray) -> np.ndarray:
    """Ensure a single light-curve sample has shape (1, input_length, 1)."""
    arr = np.asarray(x_sample, dtype=np.float32)
    if arr.ndim == 1:
        return arr[np.newaxis, :, np.newaxis]
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return arr[:, :, np.newaxis]
        if arr.shape[1] == 1:
            return arr[np.newaxis, :, :]
        return arr[:1, :, np.newaxis]
    if arr.ndim == 3:
        return arr[:1]
    raise ValueError(f"Expected 1D, 2D, or 3D sample, got shape {arr.shape}")


def _normalize_01(values: np.ndarray, reject_degenerate: bool = False) -> np.ndarray:
    """Normalize a 1D array to [0, 1], optionally raising on degenerate maps."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Attribution map contains empty or non-finite values.")
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    span = v_max - v_min
    if reject_degenerate and (v_max <= 1e-12 or span <= 1e-12):
        raise ValueError("Attribution map is degenerate (all zeros or constant).")
    if span > 1e-12:
        return np.clip((arr - v_min) / span, 0.0, 1.0)
    if v_max > 1e-12:
        return np.clip(arr / v_max, 0.0, 1.0)
    return np.zeros_like(arr, dtype=np.float64)


def build_1d_cnn(
    input_length: int = 201,
    num_classes: int = 3,
    seed: int = config.SEED,
) -> tf.keras.Model:
    """Build and compile the 1D CNN for phase-folded light-curve classification."""
    config.set_global_seed(seed)
    layers = tf.keras.layers

    inputs = layers.Input(shape=(input_length, 1), name="lightcurve_input")
    x = layers.Conv1D(32, 5, activation="relu", padding="same", name="conv1")(inputs)
    x = layers.MaxPooling1D(2, name="pool1")(x)
    x = layers.Conv1D(64, 5, activation="relu", padding="same", name="conv2")(x)
    x = layers.MaxPooling1D(2, name="pool2")(x)
    x = layers.Conv1D(128, 5, activation="relu", padding="same", name="conv3")(x)
    x = layers.MaxPooling1D(2, name="pool3")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(64, activation="relu", name="embedding")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="exoplanet_1d_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    logger.info(
        "Built 1D CNN (input_length=%d, num_classes=%d, params=%d)",
        input_length,
        num_classes,
        model.count_params(),
    )
    return model


def compute_balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights using sklearn for imbalanced targets."""
    y_arr = np.asarray(y, dtype=int).ravel()
    classes = np.unique(y_arr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    weight_dict = {int(cls): float(w) for cls, w in zip(classes, weights)}
    logger.info("Computed balanced class weights: %s", weight_dict)
    return weight_dict


def train_1d_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 40,
    batch_size: int = 64,
    seed: int = config.SEED,
    model_path: Path | str | None = None,
) -> tuple[tf.keras.Model, dict[str, list[float]]]:
    """Train the 1D CNN with class weights, early stopping, and LR scheduling."""
    X_tr = _ensure_3d(X_train)
    X_va = _ensure_3d(X_val)
    y_tr = np.asarray(y_train, dtype=int).ravel()
    y_va = np.asarray(y_val, dtype=int).ravel()

    num_classes = max(3, int(np.max(y_tr)) + 1, int(np.max(y_va)) + 1)
    model = build_1d_cnn(input_length=X_tr.shape[1], num_classes=num_classes, seed=seed)
    class_weights = compute_balanced_class_weights(y_tr)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
        ),
    ]

    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0,
    )
    history_dict: dict[str, list[float]] = {
        str(k): [float(v) for v in vals] for k, vals in history.history.items()
    }
    n_ran = len(history_dict.get("loss", []))
    best_val_loss = min(history_dict["val_loss"]) if "val_loss" in history_dict else float("nan")
    logger.info("Trained 1D CNN for %d epochs (best val_loss=%.4f)", n_ran, best_val_loss)

    if model_path is not None:
        out_path = Path(model_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(out_path)
        logger.info("Saved 1D CNN model -> %s", out_path)

    return model, history_dict


def extract_embeddings(
    model: tf.keras.Model,
    X: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract 64-dimensional penultimate embeddings from the 'embedding' layer."""
    X_3d = _ensure_3d(X)
    embedding_layer = model.get_layer("embedding")
    extractor = tf.keras.Model(inputs=model.inputs, outputs=embedding_layer.output)
    embeddings = extractor.predict(X_3d, batch_size=batch_size, verbose=0)
    logger.info("Extracted embeddings with shape %s", embeddings.shape)
    return np.asarray(embeddings, dtype=np.float32)


def plot_training_curves(
    history_dict: dict[str, list[float]],
    stem: str = "phase4_cnn_training_curves",
) -> tuple[Path, Path]:
    """Plot train vs. validation loss and accuracy curves and save at 300 DPI."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    loss_vals = history_dict.get("loss", [])
    val_loss_vals = history_dict.get("val_loss", [])
    epochs = np.arange(1, len(loss_vals) + 1)
    if loss_vals:
        axes[0].plot(epochs, loss_vals, label="Train Loss", linewidth=1.8)
    if val_loss_vals:
        axes[0].plot(epochs, val_loss_vals, label="Val Loss", linewidth=1.8, linestyle="--")
    axes[0].set_title("1D CNN Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    acc_key = "accuracy" if "accuracy" in history_dict else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history_dict else "val_acc"
    acc_vals = history_dict.get(acc_key, [])
    val_acc_vals = history_dict.get(val_acc_key, [])
    if acc_vals:
        axes[1].plot(epochs, acc_vals, label="Train Accuracy", linewidth=1.8)
    if val_acc_vals:
        axes[1].plot(epochs, val_acc_vals, label="Val Accuracy", linewidth=1.8, linestyle="--")
    axes[1].set_title("1D CNN Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    return save_figure(fig, stem)


def _compute_gradcam_1d(
    model: tf.keras.Model,
    x_tensor: tf.Tensor,
    target_class: int,
    conv_layer_name: str,
    input_length: int,
) -> np.ndarray:
    """Compute 1D Grad-CAM attribution upsampled to input_length and normalized [0, 1]."""
    conv_layer = model.get_layer(conv_layer_name)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_score = predictions[:, int(target_class)]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise ValueError("Grad-CAM gradients are None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.linalg.matvec(conv_outputs[0], pooled_grads).numpy()
    cam = np.maximum(cam, 0.0)
    if float(np.max(cam)) <= 1e-12:
        raise ValueError("Grad-CAM map is all zeros after ReLU.")

    src_grid = np.linspace(0.0, 1.0, num=len(cam))
    dst_grid = np.linspace(0.0, 1.0, num=input_length)
    cam_upsampled = np.interp(dst_grid, src_grid, cam)
    return _normalize_01(cam_upsampled, reject_degenerate=True)


def _compute_saliency_1d(
    model: tf.keras.Model,
    x_tensor: tf.Tensor,
    target_class: int,
    input_length: int,
) -> np.ndarray:
    """Compute |grad * input| 1D saliency fallback normalized to [0, 1]."""
    with tf.GradientTape() as tape:
        tape.watch(x_tensor)
        predictions = model(x_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_score = predictions[:, int(target_class)]

    input_grads = tape.gradient(class_score, x_tensor)
    if input_grads is None:
        logger.warning("Input gradients are None during saliency fallback; returning zeros.")
        return np.zeros(input_length, dtype=np.float64)

    sal = np.abs(input_grads.numpy()[0, :, 0] * x_tensor.numpy()[0, :, 0])
    return _normalize_01(sal, reject_degenerate=False)


def compute_gradcam_or_saliency_1d(
    model: tf.keras.Model,
    x_sample: np.ndarray,
    target_class: int,
    conv_layer_name: str = "conv3",
) -> tuple[np.ndarray, str]:
    """Compute 1D Grad-CAM on conv3, falling back to |grad * input| saliency."""
    x_arr = _ensure_single_sample_3d(x_sample)
    input_length = x_arr.shape[1]
    x_tensor = tf.convert_to_tensor(x_arr, dtype=tf.float32)

    try:
        heatmap = _compute_gradcam_1d(
            model=model,
            x_tensor=x_tensor,
            target_class=target_class,
            conv_layer_name=conv_layer_name,
            input_length=input_length,
        )
        return heatmap, "gradcam"
    except Exception as exc:
        logger.warning("1D Grad-CAM degenerated (%s); falling back to 1D saliency.", exc)
        saliency = _compute_saliency_1d(
            model=model,
            x_tensor=x_tensor,
            target_class=target_class,
            input_length=input_length,
        )
        return saliency, "saliency_fallback"
