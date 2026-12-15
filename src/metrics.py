"""Shared evaluation metrics, bootstrap confidence intervals, and persistence helpers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Confirmed", "Candidate", "False Positive"]
CONFIRMED_IDX = 0


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str] | None = None,
    confirmed_idx: int = CONFIRMED_IDX,
) -> dict[str, Any]:
    """Compute overall, macro/weighted, and per-class metrics from class probabilities."""
    names = class_names or CLASS_NAMES
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(names))), average=None, zero_division=0
    )

    try:
        auc_macro = float(
            roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(len(names)))
            )
        )
    except ValueError as exc:
        logger.warning("ROC-AUC macro could not be computed cleanly: %s", exc)
        auc_macro = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums), dtype=float)

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "precision_macro": float(p_mac),
        "recall_macro": float(r_mac),
        "f1_macro": float(f1_mac),
        "precision_weighted": float(p_wt),
        "recall_weighted": float(r_wt),
        "f1_weighted": float(f1_wt),
        "roc_auc_macro_ovr": auc_macro,
        "confirmed_precision": float(p_cls[confirmed_idx]),
        "confirmed_recall": float(r_cls[confirmed_idx]),
        "confirmed_f1": float(f1_cls[confirmed_idx]),
        "confirmed_support": int(sup_cls[confirmed_idx]),
        "per_class": {
            names[i]: {
                "precision": float(p_cls[i]),
                "recall": float(r_cls[i]),
                "f1": float(f1_cls[i]),
                "support": int(sup_cls[i]),
            }
            for i in range(len(names))
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }
    return metrics


def flatten_metrics_row(
    model_name: str,
    split: str,
    metrics: dict[str, Any],
    subset_desc: str = "full",
) -> dict[str, Any]:
    """Flatten nested metric dict into a single CSV-ready summary row."""
    row: dict[str, Any] = {
        "model": model_name,
        "split": split,
        "subset": subset_desc,
        "n_samples": metrics["n_samples"],
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
        "roc_auc_macro_ovr": metrics["roc_auc_macro_ovr"],
        "confirmed_precision": metrics["confirmed_precision"],
        "confirmed_recall": metrics["confirmed_recall"],
        "confirmed_f1": metrics["confirmed_f1"],
        "confirmed_support": metrics["confirmed_support"],
    }
    for cls_name, vals in metrics.get("per_class", {}).items():
        slug = cls_name.lower().replace(" ", "_")
        row[f"{slug}_precision"] = vals["precision"]
        row[f"{slug}_recall"] = vals["recall"]
        row[f"{slug}_f1"] = vals["f1"]
        row[f"{slug}_support"] = vals["support"]
    return row


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
    confirmed_idx: int = CONFIRMED_IDX,
) -> dict[str, dict[str, float]]:
    """Compute paired-resample 95% CIs for accuracy, f1_macro, auc, and confirmed metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["accuracy", "f1_macro", "roc_auc_macro_ovr", "confirmed_precision", "confirmed_recall", "confirmed_f1"]
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        m = compute_classification_metrics(y_true[idx], y_prob[idx], confirmed_idx=confirmed_idx)
        for k in keys:
            val = m[k]
            if not np.isnan(val):
                samples[k].append(float(val))

    out: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        if not vals:
            out[k] = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        else:
            arr = np.asarray(vals, dtype=float)
            out[k] = {
                "mean": float(np.mean(arr)),
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
            }
    return out


def save_metrics_bundle(
    rows: list[dict[str, Any]],
    details: dict[str, Any],
    csv_path: Path,
    json_path: Path,
) -> pd.DataFrame:
    """Save summary CSV and full JSON metrics bundle."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    logger.info("Saved metrics -> %s and %s", csv_path, json_path)
    return df
