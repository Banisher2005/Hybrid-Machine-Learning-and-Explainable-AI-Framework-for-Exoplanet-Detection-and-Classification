"""Phase 6 Stack Tier: leak-free 5-fold OOF meta-features, Plain Stack, and SQ-HMA."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from config import SEED
from src.metrics import bootstrap_metric_ci, compute_classification_metrics

logger = logging.getLogger(__name__)

PLAIN_MODELS: tuple[str, ...] = ("CNN", "RF", "XGB")
SQHMA_MODELS: tuple[str, ...] = ("CNN", "RF", "XGB", "Queue-RF", "Queue-XGB")
N_CLASSES = 3


@dataclass
class OOFMetaResult:
    """Container for leak-free OOF, validation, and test meta-feature matrices."""

    oof_probs: dict[str, np.ndarray]
    val_probs: dict[str, np.ndarray]
    test_probs: dict[str, np.ndarray]
    Z_train_oof_plain: np.ndarray
    Z_val_plain: np.ndarray
    Z_test_plain: np.ndarray
    Z_train_oof_sqhma: np.ndarray
    Z_val_sqhma: np.ndarray
    Z_test_sqhma: np.ndarray
    E_oof_train: np.ndarray
    E_val: np.ndarray
    E_test: np.ndarray
    fold_indices: list[tuple[np.ndarray, np.ndarray]]


def _make_rf(seed: int = SEED) -> RandomForestClassifier:
    """Create Phase 3/5 RandomForest base estimator."""
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        random_state=seed,
        n_jobs=-1,
    )


def _make_xgb(seed: int = SEED) -> XGBClassifier:
    """Create Phase 3/5 XGBoost base estimator."""
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        random_state=seed,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


def _compute_class_weights(y: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights dict for Keras model training."""
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def _build_1d_cnn(
    input_shape: tuple[int, int],
    n_classes: int = N_CLASSES,
    seed: int = SEED,
) -> tuple[Any, Any]:
    """Build Phase 4 1D CNN classifier and its 64-d penultimate embedding extractor."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=input_shape, name="lightcurve_input")
    x = tf.keras.layers.Conv1D(32, 5, activation="relu", padding="same")(inputs)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(64, 5, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(128, 5, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.3, seed=seed)(x)
    x = tf.keras.layers.Flatten()(x)
    emb = tf.keras.layers.Dense(64, activation="relu", name="embedding")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="probs")(emb)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    emb_model = tf.keras.Model(inputs=inputs, outputs=emb)
    return model, emb_model


def _split_inner_es(
    y_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create an internal stratified train/ES-val split so held-out folds stay untouched."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    fit_idx, es_idx = next(splitter.split(np.zeros(len(y_tr)), y_tr))
    return fit_idx, es_idx


def default_cnn_fit_predict(
    X_lc_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_arrays: list[np.ndarray],
    seed: int = SEED,
    epochs: int = 40,
    batch_size: int = 64,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Train 1D CNN with class weights & EarlyStopping; predict probs and embeddings."""
    import tensorflow as tf

    fit_idx, es_idx = _split_inner_es(y_tr, seed=seed)
    model, emb_model = _build_1d_cnn(X_lc_tr.shape[1:], n_classes=N_CLASSES, seed=seed)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]
    model.fit(
        X_lc_tr[fit_idx],
        y_tr[fit_idx],
        validation_data=(X_lc_tr[es_idx], y_tr[es_idx]),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=_compute_class_weights(y_tr[fit_idx]),
        callbacks=callbacks,
        verbose=0,
    )
    probs = [np.asarray(model.predict(arr, batch_size=batch_size, verbose=0)) for arr in eval_arrays]
    embs = [np.asarray(emb_model.predict(arr, batch_size=batch_size, verbose=0)) for arr in eval_arrays]
    return probs, embs


def _apply_smote_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE strictly inside a training fold, adapting k_neighbors if classes are tiny."""
    min_count = int(np.bincount(y_tr).min())
    if min_count < 2:
        logger.warning("Skipping SMOTE in fold because minority class count=%d < 2.", min_count)
        return X_tr, y_tr
    k_neighbors = min(5, min_count - 1)
    if k_neighbors < 5:
        logger.warning("Reducing SMOTE k_neighbors to %d (min class count=%d).", k_neighbors, min_count)
    smote = SMOTE(random_state=seed, k_neighbors=k_neighbors)
    return smote.fit_resample(X_tr, y_tr)


def _run_oof_cnn(
    X_lc_train: np.ndarray,
    y_train: np.ndarray,
    X_lc_val: np.ndarray,
    X_lc_test: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    cnn_runner: Callable[..., tuple[list[np.ndarray], list[np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 5-fold OOF 1D CNN (producing leak-free OOF probs + embeddings) and full-train CNN."""
    n_train = len(y_train)
    oof_probs = np.full((n_train, N_CLASSES), np.nan, dtype=float)
    oof_embs: np.ndarray | None = None

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        logger.info("Training OOF 1D CNN fold %d/%d", fold_idx + 1, len(folds))
        p_list, e_list = cnn_runner(
            X_lc_train[tr_idx], y_train[tr_idx], [X_lc_train[val_idx]], seed=seed + fold_idx
        )
        oof_probs[val_idx] = p_list[0]
        if oof_embs is None:
            oof_embs = np.full((n_train, e_list[0].shape[1]), np.nan, dtype=float)
        oof_embs[val_idx] = e_list[0]

    assert oof_embs is not None
    logger.info("Training full-train 1D CNN for val/test predictions and embeddings")
    full_probs, full_embs = cnn_runner(
        X_lc_train, y_train, [X_lc_val, X_lc_test], seed=seed
    )
    return oof_probs, full_probs[0], full_probs[1], oof_embs, full_embs[0], full_embs[1]


def _run_oof_tree(
    name: str,
    estimator: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run 5-fold OOF with fold-local SMOTE and full-train fit for a tree classifier."""
    n_train = len(y_train)
    oof_probs = np.full((n_train, N_CLASSES), np.nan, dtype=float)

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        logger.info("Training OOF %s fold %d/%d", name, fold_idx + 1, len(folds))
        X_res, y_res = _apply_smote_fold(X_train[tr_idx], y_train[tr_idx], seed=seed + fold_idx)
        clf = clone(estimator)
        clf.fit(X_res, y_res)
        oof_probs[val_idx] = clf.predict_proba(X_train[val_idx])

    logger.info("Training full-train %s on 100%% of training split", name)
    X_full_res, y_full_res = _apply_smote_fold(X_train, y_train, seed=seed)
    full_clf = clone(estimator)
    full_clf.fit(X_full_res, y_full_res)
    return oof_probs, full_clf.predict_proba(X_val), full_clf.predict_proba(X_test)


def assemble_meta_matrix(
    probs_by_model: dict[str, np.ndarray],
    model_order: tuple[str, ...],
) -> np.ndarray:
    """Concatenate `(N, 3)` probability blocks in `model_order` and validate finiteness."""
    blocks = [np.asarray(probs_by_model[m], dtype=float) for m in model_order]
    Z = np.hstack(blocks)
    if np.isnan(Z).any():
        raise ValueError(f"NaN values detected in meta-feature matrix for {model_order}")
    expected_cols = N_CLASSES * len(model_order)
    if Z.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} meta-feature columns, got {Z.shape[1]}")
    return Z


def _validate_probability_matrix(name: str, probs: np.ndarray) -> None:
    """Ensure a probability matrix has shape (N, 3), no NaNs, and unit row sums."""
    if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
        raise ValueError(f"{name} probabilities must have shape (N, {N_CLASSES}), got {probs.shape}")
    if np.isnan(probs).any():
        raise ValueError(f"{name} probabilities contain NaNs.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{name} probability rows do not sum to 1.0.")


def _package_oof_result(
    oof_probs: dict[str, np.ndarray],
    val_probs: dict[str, np.ndarray],
    test_probs: dict[str, np.ndarray],
    E_oof: np.ndarray,
    E_val: np.ndarray,
    E_test: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> OOFMetaResult:
    """Validate OOF probability matrices and assemble Plain Stack and SQ-HMA matrices."""
    for name, arr in oof_probs.items():
        _validate_probability_matrix(f"{name}_oof", arr)
    return OOFMetaResult(
        oof_probs=oof_probs,
        val_probs=val_probs,
        test_probs=test_probs,
        Z_train_oof_plain=assemble_meta_matrix(oof_probs, PLAIN_MODELS),
        Z_val_plain=assemble_meta_matrix(val_probs, PLAIN_MODELS),
        Z_test_plain=assemble_meta_matrix(test_probs, PLAIN_MODELS),
        Z_train_oof_sqhma=assemble_meta_matrix(oof_probs, SQHMA_MODELS),
        Z_val_sqhma=assemble_meta_matrix(val_probs, SQHMA_MODELS),
        Z_test_sqhma=assemble_meta_matrix(test_probs, SQHMA_MODELS),
        E_oof_train=E_oof,
        E_val=E_val,
        E_test=E_test,
        fold_indices=folds,
    )


def build_oof_meta_features(
    X_tab_train: np.ndarray,
    X_lc_train: np.ndarray,
    y_train: np.ndarray,
    X_tab_val: np.ndarray,
    X_lc_val: np.ndarray,
    X_tab_test: np.ndarray,
    X_lc_test: np.ndarray,
    seed: int = SEED,
    n_splits: int = 5,
    rf_estimator: BaseEstimator | None = None,
    xgb_estimator: BaseEstimator | None = None,
    cnn_runner: Callable[..., tuple[list[np.ndarray], list[np.ndarray]]] | None = None,
) -> OOFMetaResult:
    """Build leak-free 5-fold OOF, val, and test meta-features for Plain Stack and SQ-HMA.

    Uses one shared `StratifiedKFold` partition, fold-local SMOTE, and 5-fold OOF 1D CNN
    embeddings (`E_oof_train`) for Queue-RF/Queue-XGB so no val/test or in-fold leakage occurs.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tr, va) for tr, va in skf.split(X_tab_train, y_train)]
    rf = rf_estimator if rf_estimator is not None else _make_rf(seed)
    xgb = xgb_estimator if xgb_estimator is not None else _make_xgb(seed)
    runner = cnn_runner if cnn_runner is not None else default_cnn_fit_predict

    cnn_oof, cnn_val, cnn_test, E_oof, E_val, E_test = _run_oof_cnn(
        X_lc_train, y_train, X_lc_val, X_lc_test, folds, seed, runner
    )
    rf_oof, rf_val, rf_test = _run_oof_tree(
        "RF", rf, X_tab_train, y_train, X_tab_val, X_tab_test, folds, seed
    )
    xgb_oof, xgb_val, xgb_test = _run_oof_tree(
        "XGB", xgb, X_tab_train, y_train, X_tab_val, X_tab_test, folds, seed
    )
    qrf_oof, qrf_val, qrf_test = _run_oof_tree(
        "Queue-RF", rf, np.hstack([X_tab_train, E_oof]), y_train,
        np.hstack([X_tab_val, E_val]), np.hstack([X_tab_test, E_test]), folds, seed,
    )
    qxgb_oof, qxgb_val, qxgb_test = _run_oof_tree(
        "Queue-XGB", xgb, np.hstack([X_tab_train, E_oof]), y_train,
        np.hstack([X_tab_val, E_val]), np.hstack([X_tab_test, E_test]), folds, seed,
    )
    oof_probs = {"CNN": cnn_oof, "RF": rf_oof, "XGB": xgb_oof, "Queue-RF": qrf_oof, "Queue-XGB": qxgb_oof}
    val_probs = {"CNN": cnn_val, "RF": rf_val, "XGB": xgb_val, "Queue-RF": qrf_val, "Queue-XGB": qxgb_val}
    test_probs = {"CNN": cnn_test, "RF": rf_test, "XGB": xgb_test, "Queue-RF": qrf_test, "Queue-XGB": qxgb_test}
    return _package_oof_result(oof_probs, val_probs, test_probs, E_oof, E_val, E_test, folds)


def _build_meta_learners(seed: int = SEED) -> dict[str, BaseEstimator]:
    """Instantiate candidate Phase 6 meta-learners."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss",
        ),
    }


def _selection_key(val_metrics: dict[str, Any]) -> tuple[float, float]:
    """Validation selection key: primary `f1_macro`, tie-broken by `confirmed_f1`."""
    return (float(val_metrics["f1_macro"]), float(val_metrics["confirmed_f1"]))


def train_and_select_meta_learner(
    Z_train_oof: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit LogisticRegression and XGBoost on OOF meta-features, select on val, test once.

    Selection strictly uses validation `(f1_macro, confirmed_f1)` — `Z_test` and
    `y_test` are never inspected until the winning meta-learner has been chosen.
    """
    candidates = _build_meta_learners(seed=seed)
    val_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, BaseEstimator] = {}

    for name, clf in candidates.items():
        clf.fit(Z_train_oof, y_train)
        val_prob = clf.predict_proba(Z_val)
        val_metrics = compute_classification_metrics(y_val, val_prob)
        fitted_models[name] = clf
        val_results[name] = val_metrics
        logger.info(
            "Meta-learner %s val: f1_macro=%.4f confirmed_f1=%.4f",
            name, val_metrics["f1_macro"], val_metrics["confirmed_f1"],
        )

    best_name = max(val_results, key=lambda n: _selection_key(val_results[n]))
    best_model = fitted_models[best_name]
    logger.info("Selected meta-learner on val: %s", best_name)

    test_prob = best_model.predict_proba(Z_test)
    test_metrics = compute_classification_metrics(y_test, test_prob)
    return {
        "selected_name": best_name,
        "selected_model": best_model,
        "val_metrics_by_candidate": val_results,
        "selected_val_metrics": val_results[best_name],
        "test_probs": test_prob,
        "test_metrics": test_metrics,
    }


def compute_test_benchmarks_with_ci(
    y_test: np.ndarray,
    test_probs_by_model: dict[str, np.ndarray],
    n_resamples: int = 1000,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """Compute test classification metrics and paired 95% bootstrap CIs for all models."""
    benchmarks: dict[str, dict[str, Any]] = {}
    for model_name, y_prob in test_probs_by_model.items():
        metrics = compute_classification_metrics(y_test, y_prob)
        ci = bootstrap_metric_ci(y_test, y_prob, n_resamples=n_resamples, seed=seed)
        benchmarks[model_name] = {"metrics": metrics, "bootstrap_ci_95": ci}
    return benchmarks


def evaluate_stack_tier(
    meta_bundle: OOFMetaResult,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    """Train Plain Stack (9 cols) and SQ-HMA (15 cols), plus paired bootstrap CIs."""
    plain_res = train_and_select_meta_learner(
        meta_bundle.Z_train_oof_plain,
        y_train,
        meta_bundle.Z_val_plain,
        y_val,
        meta_bundle.Z_test_plain,
        y_test,
        seed=seed,
    )
    sqhma_res = train_and_select_meta_learner(
        meta_bundle.Z_train_oof_sqhma,
        y_train,
        meta_bundle.Z_val_sqhma,
        y_val,
        meta_bundle.Z_test_sqhma,
        y_test,
        seed=seed,
    )
    all_test_probs = {
        **meta_bundle.test_probs,
        "Plain Stack": plain_res["test_probs"],
        "SQ-HMA": sqhma_res["test_probs"],
    }
    benchmarks = compute_test_benchmarks_with_ci(
        y_test, all_test_probs, n_resamples=n_resamples, seed=seed
    )
    return {
        "plain_stack": plain_res,
        "sq_hma": sqhma_res,
        "benchmarks": benchmarks,
    }
