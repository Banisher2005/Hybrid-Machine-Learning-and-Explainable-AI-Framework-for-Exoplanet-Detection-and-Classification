"""Unit tests for Phase 7 Explainable AI (`src/xai.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

import config
from src.xai import (
    build_xai_vs_astrophysics_table,
    compute_shap_tree_explanations,
    summarize_queue_embedding_share,
)


def test_summarize_queue_embedding_share_collapses_64_dims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify emb_0..emb_63 collapse into one CNN-embedding group and shares sum to 100%."""
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)

    rows = [
        {"feature": "koi_model_snr", "mean_abs_shap": 0.40},
        {"feature": "koi_depth", "mean_abs_shap": 0.25},
        {"feature": "koi_period", "mean_abs_shap": 0.15},
    ]
    for i in range(64):
        rows.append({"feature": f"emb_{i}", "mean_abs_shap": 0.20 / 64.0})
    importance_df = pd.DataFrame(rows)

    collapsed_df, cnn_share_pct = summarize_queue_embedding_share(
        importance_df,
        emb_prefix="emb_",
        stem="test_collapsed",
    )

    assert len(collapsed_df) == 4
    assert not any(f.startswith("emb_") for f in collapsed_df["feature"])
    assert "CNN-embedding (64-d total)" in set(collapsed_df["feature"])
    assert collapsed_df["rank"].tolist() == [1, 2, 3, 4]
    assert np.isclose(collapsed_df["importance_share_pct"].sum(), 100.0, atol=1e-6)
    assert np.isclose(cnn_share_pct, 20.0, atol=1e-6)
    assert (tmp_path / "test_collapsed.png").exists()
    assert (tmp_path / "test_collapsed.pdf").exists()


def test_compute_shap_tree_explanations_multiclass() -> None:
    """Verify TreeSHAP on a tiny 3-class XGBClassifier returns (N, F) Confirmed SHAP values."""
    rng = np.random.default_rng(42)
    n_rows, n_features = 36, 5
    X = rng.normal(size=(n_rows, n_features))
    y = np.array([i % 3 for i in range(n_rows)], dtype=int)
    # Inject class signal so tree splits produce non-zero SHAP values.
    X[y == 0, 0] += 2.0
    X[y == 1, 1] += 2.0
    X[y == 2, 2] += 2.0

    feature_names = ["koi_depth", "koi_period", "koi_model_snr", "koi_duration", "koi_prad"]
    model = XGBClassifier(
        n_estimators=6,
        max_depth=3,
        learning_rate=0.2,
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(X, y)

    shap_conf, X_sub, imp_df = compute_shap_tree_explanations(
        model=model,
        X_sample=X,
        feature_names=feature_names,
        confirmed_idx=0,
        max_samples=20,
        seed=42,
    )

    assert X_sub.shape == (20, n_features)
    assert shap_conf.shape == (20, n_features)
    assert np.all(np.isfinite(shap_conf))
    assert list(imp_df.columns) == ["rank", "feature", "mean_abs_shap", "importance_share_pct"]
    assert imp_df["rank"].tolist() == [1, 2, 3, 4, 5]
    assert np.all(np.diff(imp_df["mean_abs_shap"].to_numpy()) <= 1e-12)
    assert np.isclose(imp_df["importance_share_pct"].sum(), 100.0, atol=1e-6)

    shap_conf_2, X_sub_2, _ = compute_shap_tree_explanations(
        model=model,
        X_sample=X,
        feature_names=feature_names,
        confirmed_idx=0,
        max_samples=20,
        seed=42,
    )
    np.testing.assert_allclose(X_sub, X_sub_2)
    np.testing.assert_allclose(shap_conf, shap_conf_2)


def test_build_xai_vs_astrophysics_table(tmp_path: Path) -> None:
    """Verify xai_vs_astrophysics CSV schema, exact computed ranks, and physical checks."""
    # Unsorted input to verify ranks are strictly recomputed from mean_abs_shap.
    importance_df = pd.DataFrame([
        {"feature": "koi_steff", "mean_abs_shap": 0.08},
        {"feature": "koi_model_snr", "mean_abs_shap": 0.45},
        {"feature": "ra", "mean_abs_shap": 0.02},
        {"feature": "koi_depth", "mean_abs_shap": 0.30},
        {"feature": "koi_period", "mean_abs_shap": 0.15},
    ])
    out_csv = tmp_path / "xai_vs_astrophysics.csv"

    table = build_xai_vs_astrophysics_table(importance_df, top_n=5, out_path=out_csv)

    expected_cols = [
        "shap_rank",
        "feature",
        "mean_abs_shap",
        "importance_share_pct",
        "astrophysical_category",
        "expected_physical_role",
        "agrees_with_astrophysics",
    ]
    assert out_csv.exists()
    assert list(table.columns) == expected_cols
    assert table["shap_rank"].tolist() == [1, 2, 3, 4, 5]
    assert table["feature"].tolist() == [
        "koi_model_snr",
        "koi_depth",
        "koi_period",
        "koi_steff",
        "ra",
    ]
    assert table.loc[table["feature"] == "koi_model_snr", "agrees_with_astrophysics"].iloc[0] == True  # noqa: E712
    assert table.loc[table["feature"] == "ra", "agrees_with_astrophysics"].iloc[0] == False  # noqa: E712

    reloaded = pd.read_csv(out_csv)
    assert list(reloaded.columns) == expected_cols
    assert len(reloaded) == 5
