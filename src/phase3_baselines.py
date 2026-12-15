"""Phase 3: Random Forest and XGBoost tabular baselines with 5-fold SMOTE pipeline CV."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

import config
from src.metrics import (
    CLASS_NAMES,
    compute_classification_metrics,
    flatten_metrics_row,
    save_metrics_bundle,
)
from src.plotting import plot_confusion_matrices

logger = logging.getLogger(__name__)

CV_METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "f1_macro",
    "roc_auc_macro_ovr",
    "confirmed_precision",
    "confirmed_recall",
    "confirmed_f1",
)


def make_rf_baseline(seed: int = config.SEED) -> RandomForestClassifier:
    """Create the Phase 3 Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        random_state=seed,
        n_jobs=-1,
    )


def make_xgb_baseline(seed: int = config.SEED) -> XGBClassifier:
    """Create the Phase 3 XGBoost classifier."""
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        random_state=seed,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


def cross_validate_with_smote(
    model_factory: Callable[[], Any],
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = config.SEED,
) -> dict[str, dict[str, float]]:
    """Run 5-fold CV on un-resampled train with SMOTE inside each fold via imblearn Pipeline."""
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X_train, y_train, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X_train, y_train)

    fold_scores: dict[str, list[float]] = {k: [] for k in CV_METRIC_KEYS}
    for fold_idx, (tr_idx, va_idx) in enumerate(split_iter):
        y_tr_fold = y_train[tr_idx]
        min_count = int(np.bincount(y_tr_fold).min())
        k_neighbors = max(1, min(5, min_count - 1))
        pipe = ImbPipeline([
            ("smote", SMOTE(random_state=seed + fold_idx, k_neighbors=k_neighbors)),
            ("clf", model_factory()),
        ])
        pipe.fit(X_train[tr_idx], y_tr_fold)
        y_prob = pipe.predict_proba(X_train[va_idx])
        metrics = compute_classification_metrics(y_train[va_idx], y_prob)
        for k in CV_METRIC_KEYS:
            fold_scores[k].append(float(metrics[k]))

    summary: dict[str, dict[str, float]] = {}
    for k, vals in fold_scores.items():
        arr = np.asarray(vals, dtype=float)
        summary[k] = {"mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr))}
    logger.info(
        "%s %d-fold CV: acc=%.4f+/-%.4f | f1_macro=%.4f+/-%.4f | conf_f1=%.4f+/-%.4f",
        model_name,
        n_splits,
        summary["accuracy"]["mean"],
        summary["accuracy"]["std"],
        summary["f1_macro"]["mean"],
        summary["f1_macro"]["std"],
        summary["confirmed_f1"]["mean"],
        summary["confirmed_f1"]["std"],
    )
    return summary


def train_evaluate_baseline(
    model_factory: Callable[[], Any],
    model_name: str,
    model_filename: str,
    fig_stem: str,
    data: dict[str, np.ndarray],
    models_dir: Path,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Cross-validate on un-resampled train, fit on SMOTE train, evaluate val/test, and plot CM."""
    cv_summary = cross_validate_with_smote(
        model_factory,
        model_name,
        data["X_train"],
        data["y_train"],
        groups=data.get("train_kepid"),
    )

    clf = model_factory()
    clf.fit(data["X_train_smote"], data["y_train_smote"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, models_dir / model_filename)
    logger.info("Saved %s model -> %s", model_name, models_dir / model_filename)

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {"cv_5fold": cv_summary}
    for split_name, X_key, y_key in (("val", "X_val", "y_val"), ("test", "X_test", "y_test")):
        y_prob = clf.predict_proba(data[X_key])
        metrics = compute_classification_metrics(data[y_key], y_prob)
        rows.append(flatten_metrics_row(model_name, split_name, metrics, subset_desc="full"))
        details[split_name] = metrics
        logger.info(
            "%s %-4s: acc=%.4f, f1_macro=%.4f, auc=%.4f, conf_p=%.4f, conf_r=%.4f, conf_f1=%.4f",
            model_name,
            split_name,
            metrics["accuracy"],
            metrics["f1_macro"],
            metrics["roc_auc_macro_ovr"],
            metrics["confirmed_precision"],
            metrics["confirmed_recall"],
            metrics["confirmed_f1"],
        )

    test_m = details["test"]
    plot_confusion_matrices(
        np.asarray(test_m["confusion_matrix"], dtype=int),
        np.asarray(test_m["confusion_matrix_normalized"], dtype=float),
        CLASS_NAMES,
        title=f"{model_name} Baseline (Test)",
        stem=fig_stem,
    )
    return clf, rows, details


def run_phase3(force: bool = False) -> pd.DataFrame:
    """Execute Phase 3 RF & XGBoost baselines, CV, evaluation, and artifact saving."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    csv_path = config.TABLES_DIR / "phase3_baselines.csv"
    json_path = config.TABLES_DIR / "phase3_baselines.json"
    rf_path = config.MODELS_DIR / "rf_baseline.joblib"
    xgb_path = config.MODELS_DIR / "xgb_baseline.joblib"
    required = [csv_path, json_path, rf_path, xgb_path]

    if not force and all(p.exists() for p in required):
        logger.info("Phase 3 outputs already exist; skipping (use --force to regenerate).")
        return pd.read_csv(csv_path)

    npz = np.load(config.DATA_PROCESSED / "splits_arrays.npz", allow_pickle=True)
    data = {k: npz[k] for k in npz.files}

    specs = [
        (make_rf_baseline, "RandomForest", "rf_baseline.joblib", "phase3_rf_confusion"),
        (make_xgb_baseline, "XGBoost", "xgb_baseline.joblib", "phase3_xgb_confusion"),
    ]
    all_rows: list[dict[str, Any]] = []
    all_details: dict[str, Any] = {}
    for factory, name, fname, stem in specs:
        _, rows, details = train_evaluate_baseline(factory, name, fname, stem, data, config.MODELS_DIR)
        all_rows.extend(rows)
        all_details[name] = details

    df = save_metrics_bundle(all_rows, all_details, csv_path, json_path)
    logger.info("Phase 3 complete: saved %d baseline evaluation rows.", len(df))
    return df
