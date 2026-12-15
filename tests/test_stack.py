"""Smoke and leakage tests for Phase 6 Stack Tier (`src/stack_tier.py`)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.stack_tier import (
    PLAIN_MODELS,
    SQHMA_MODELS,
    build_oof_meta_features,
    evaluate_stack_tier,
    train_and_select_meta_learner,
)


def _make_synthetic_dataset(
    n_train: int = 90,
    n_val: int = 30,
    n_test: int = 30,
    n_tab: int = 8,
    lc_len: int = 201,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate separable 3-class tabular + light-curve arrays for smoke testing."""
    rng = np.random.default_rng(seed)

    def _split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.tile(np.array([0, 1, 2]), n // 3 + 1)[:n]
        rng.shuffle(y)
        x_tab = rng.normal(0.0, 1.0, size=(n, n_tab)) + (y[:, None] - 1.0) * 0.8
        x_lc = rng.normal(0.0, 0.2, size=(n, lc_len, 1))
        x_lc[:, 95:106, 0] -= (y[:, None] + 1.0) * 0.3
        return x_tab, x_lc, y

    x_tab_tr, x_lc_tr, y_tr = _split(n_train)
    x_tab_va, x_lc_va, y_va = _split(n_val)
    x_tab_te, x_lc_te, y_te = _split(n_test)
    return {
        "X_tab_train": x_tab_tr,
        "X_lc_train": x_lc_tr,
        "y_train": y_tr,
        "X_tab_val": x_tab_va,
        "X_lc_val": x_lc_va,
        "y_val": y_va,
        "X_tab_test": x_tab_te,
        "X_lc_test": x_lc_te,
        "y_test": y_te,
    }


def _fast_cnn_runner(
    X_lc_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_arrays: list[np.ndarray],
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fast deterministic proxy for the 1D CNN returning 3-class probs and 64-d embeddings."""
    feat_tr = X_lc_tr[:, 90:111, 0]
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(feat_tr, y_tr)

    probs_out: list[np.ndarray] = []
    embs_out: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 0.2, size=(feat_tr.shape[1], 64))
    for arr in eval_arrays:
        feat = arr[:, 90:111, 0]
        probs_out.append(clf.predict_proba(feat))
        embs_out.append(np.tanh(feat @ proj))
    return probs_out, embs_out


def test_oof_shapes_row_sums_and_no_nans() -> None:
    """Plain Stack has 9 cols, SQ-HMA has 15 cols, and all OOF prob rows sum to 1.0."""
    data = _make_synthetic_dataset()
    rf_fast = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=42)
    xgb_fast = XGBClassifier(
        n_estimators=20, max_depth=3, learning_rate=0.1, random_state=42, eval_metric="mlogloss"
    )

    bundle = build_oof_meta_features(
        X_tab_train=data["X_tab_train"],
        X_lc_train=data["X_lc_train"],
        y_train=data["y_train"],
        X_tab_val=data["X_tab_val"],
        X_lc_val=data["X_lc_val"],
        X_tab_test=data["X_tab_test"],
        X_lc_test=data["X_lc_test"],
        seed=42,
        n_splits=5,
        rf_estimator=rf_fast,
        xgb_estimator=xgb_fast,
        cnn_runner=_fast_cnn_runner,
    )

    assert bundle.Z_train_oof_plain.shape == (len(data["y_train"]), 3 * len(PLAIN_MODELS))
    assert bundle.Z_val_plain.shape == (len(data["y_val"]), 9)
    assert bundle.Z_test_plain.shape == (len(data["y_test"]), 9)

    assert bundle.Z_train_oof_sqhma.shape == (len(data["y_train"]), 3 * len(SQHMA_MODELS))
    assert bundle.Z_val_sqhma.shape == (len(data["y_val"]), 15)
    assert bundle.Z_test_sqhma.shape == (len(data["y_test"]), 15)

    for name, probs in bundle.oof_probs.items():
        assert not np.isnan(probs).any(), f"NaNs found in {name} OOF probs"
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6), f"{name} OOF rows do not sum to 1"

    seen_val_indices = np.concatenate([va for _, va in bundle.fold_indices])
    assert len(bundle.fold_indices) == 5
    assert np.array_equal(np.sort(seen_val_indices), np.arange(len(data["y_train"])))


def test_meta_learner_selection_ignores_test_split() -> None:
    """Adversarial Z_test/y_test corruption must never alter meta-learner choice or val scores."""
    data = _make_synthetic_dataset()
    rf_fast = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=42)
    xgb_fast = XGBClassifier(
        n_estimators=20, max_depth=3, learning_rate=0.1, random_state=42, eval_metric="mlogloss"
    )
    bundle = build_oof_meta_features(
        X_tab_train=data["X_tab_train"],
        X_lc_train=data["X_lc_train"],
        y_train=data["y_train"],
        X_tab_val=data["X_tab_val"],
        X_lc_val=data["X_lc_val"],
        X_tab_test=data["X_tab_test"],
        X_lc_test=data["X_lc_test"],
        seed=42,
        rf_estimator=rf_fast,
        xgb_estimator=xgb_fast,
        cnn_runner=_fast_cnn_runner,
    )

    clean = train_and_select_meta_learner(
        bundle.Z_train_oof_sqhma,
        data["y_train"],
        bundle.Z_val_sqhma,
        data["y_val"],
        bundle.Z_test_sqhma,
        data["y_test"],
        seed=42,
    )

    rng = np.random.default_rng(999)
    adv_Z_test = rng.uniform(0.0, 1.0, size=bundle.Z_test_sqhma.shape)
    adv_y_test = (data["y_test"] + 1) % 3
    adversarial = train_and_select_meta_learner(
        bundle.Z_train_oof_sqhma,
        data["y_train"],
        bundle.Z_val_sqhma,
        data["y_val"],
        adv_Z_test,
        adv_y_test,
        seed=42,
    )

    assert clean["selected_name"] == adversarial["selected_name"]
    assert clean["selected_val_metrics"] == adversarial["selected_val_metrics"]


def test_evaluate_stack_tier_returns_all_benchmarks_and_cis() -> None:
    """End-to-end stack evaluation benchmarks all 7 models with 95% bootstrap CIs."""
    data = _make_synthetic_dataset()
    rf_fast = RandomForestClassifier(n_estimators=15, max_depth=5, random_state=42)
    xgb_fast = XGBClassifier(
        n_estimators=15, max_depth=3, learning_rate=0.1, random_state=42, eval_metric="mlogloss"
    )
    bundle = build_oof_meta_features(
        X_tab_train=data["X_tab_train"],
        X_lc_train=data["X_lc_train"],
        y_train=data["y_train"],
        X_tab_val=data["X_tab_val"],
        X_lc_val=data["X_lc_val"],
        X_tab_test=data["X_tab_test"],
        X_lc_test=data["X_lc_test"],
        seed=42,
        rf_estimator=rf_fast,
        xgb_estimator=xgb_fast,
        cnn_runner=_fast_cnn_runner,
    )
    results = evaluate_stack_tier(
        bundle,
        data["y_train"],
        data["y_val"],
        data["y_test"],
        seed=42,
        n_resamples=50,
    )
    expected_models = {"CNN", "RF", "XGB", "Queue-RF", "Queue-XGB", "Plain Stack", "SQ-HMA"}
    assert set(results["benchmarks"].keys()) == expected_models
    for model_name, entry in results["benchmarks"].items():
        ci = entry["bootstrap_ci_95"]["f1_macro"]
        assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"], f"Bad CI for {model_name}"
