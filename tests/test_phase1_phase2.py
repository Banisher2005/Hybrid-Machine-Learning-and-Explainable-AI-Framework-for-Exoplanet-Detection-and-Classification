"""Tests for Phase 1 leakage audit and Phase 2 grouped preprocessing."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import config
from src.phase1_eda import DISPOSITION_MAP, audit_and_filter_features
from src.phase2_preprocess import fit_transform_tabular, grouped_stratified_split

FORBIDDEN_LEAK_PREFIXES = ("koi_fpflag_", "fpp_prob", "koi_score", "koi_pdisposition", "pl_name")


def _make_synthetic_catalog(n_rows: int = 240, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic KOI catalog with repeated kepids and leakage columns."""
    rng = np.random.default_rng(seed)
    kepids = np.repeat(np.arange(1000, 1000 + n_rows // 2), 2)
    targets = np.tile([0, 0, 0, 1, 1, 2, 2, 2, 2, 2], n_rows // 10)
    rng.shuffle(targets)
    rev_map = {v: k for k, v in DISPOSITION_MAP.items()}

    df = pd.DataFrame({
        "kepoi_name": [f"K{i:05d}.01" for i in range(n_rows)],
        "kepid": kepids,
        "koi_disposition": [rev_map[int(t)] for t in targets],
        "target": targets,
        "koi_pdisposition": [rev_map[int(t)] for t in targets],
        "koi_score": np.where(targets == 0, 0.95, 0.05),
        "koi_fpflag_nt": (targets == 2).astype(int),
        "koi_fpflag_ss": np.zeros(n_rows, dtype=int),
        "fpp_prob": np.where(targets == 2, 0.9, 0.05),
        "pl_name": [f"Kepler-{i} b" if t == 0 else np.nan for i, t in enumerate(targets)],
        "high_missing_col": [1.0 if i < 20 else np.nan for i in range(n_rows)],
        "constant_col": np.ones(n_rows, dtype=float),
        "hidden_auc_leak": targets.astype(float) * 10.0 + rng.normal(0, 0.05, n_rows),
        "koi_period": rng.lognormal(mean=2.0, sigma=0.8, size=n_rows),
        "koi_depth": rng.lognormal(mean=5.0, sigma=0.6, size=n_rows),
        "koi_model_snr": rng.uniform(5.0, 80.0, size=n_rows),
    })
    df.loc[rng.choice(n_rows, size=24, replace=False), "koi_period"] = np.nan
    return df


def test_phase1_leakage_audit_and_filtering() -> None:
    """Ensure Phase 1 removes explicit vetting, post-label, high-missing, constant, and high-AUC leaks."""
    df = _make_synthetic_catalog()
    kept, audit_df, _ = audit_and_filter_features(df, missing_thresh=0.60, auc_thresh=0.85)

    assert set(df["target"].unique()) == {0, 1, 2}
    for col in kept:
        assert not any(col.startswith(p) for p in FORBIDDEN_LEAK_PREFIXES), f"Leakage col retained: {col}"
    assert "hidden_auc_leak" not in kept
    assert "high_missing_col" not in kept
    assert "constant_col" not in kept
    assert set(["koi_period", "koi_depth", "koi_model_snr"]).issubset(set(kept))

    audit_cats = dict(zip(audit_df["column"], audit_df["category"]))
    assert audit_cats["koi_score"] == "vetting_score"
    assert audit_cats["hidden_auc_leak"] == "automated_auc_leakage"
    assert audit_cats["high_missing_col"] == "missing_gt_60pct"
    assert audit_cats["constant_col"] == "constant_column"


def test_phase2_grouped_split_and_train_only_stats() -> None:
    """Verify zero ID/kepid overlap, <=1pp class ratio drift, and train-only imputer/scaler stats."""
    df = _make_synthetic_catalog(n_rows=300, seed=42)
    features = ["koi_period", "koi_depth", "koi_model_snr"]
    split_idx = grouped_stratified_split(df, group_col="kepid", target_col="target", seed=42)

    tr, va, te = split_idx["train"], split_idx["val"], split_idx["test"]
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert set(df.iloc[a]["kepoi_name"]).isdisjoint(set(df.iloc[b]["kepoi_name"]))
        assert set(df.iloc[a]["kepid"]).isdisjoint(set(df.iloc[b]["kepid"]))

    full_ratios = np.bincount(df["target"], minlength=3) / len(df)
    for sp_name, idx in (("val", va), ("test", te)):
        sp_ratios = np.bincount(df.iloc[idx]["target"], minlength=3) / len(idx)
        max_pp = float(np.max(np.abs(sp_ratios - full_ratios)) * 100.0)
        assert max_pp <= 1.0, f"{sp_name} ratio drifted by {max_pp:.3f} pp"

    X_all = df[features].to_numpy(dtype=float)
    y_all = df["target"].to_numpy(dtype=int)
    res = fit_transform_tabular(X_all[tr], X_all[va], X_all[te], y_all[tr], seed=42)

    expected_tr_median = np.nanmedian(X_all[tr], axis=0)
    full_median = np.nanmedian(X_all, axis=0)
    assert np.allclose(res["imputer"].statistics_, expected_tr_median)
    assert not np.allclose(res["imputer"].statistics_, full_median)

    X_tr_imp = res["imputer"].transform(X_all[tr])
    X_all_imp = res["imputer"].transform(X_all)
    assert np.allclose(res["scaler"].mean_, np.mean(X_tr_imp, axis=0))
    assert not np.allclose(res["scaler"].mean_, np.mean(X_all_imp, axis=0))

    smote_counts = np.bincount(res["y_train_smote"], minlength=3)
    assert len(set(smote_counts.tolist())) == 1
    assert len(res["X_train"]) == len(tr)


@pytest.mark.skipif(
    not (config.DATA_INTERIM / "cleaned_koi.parquet").exists()
    or not (config.DATA_PROCESSED / "splits_arrays.npz").exists(),
    reason="Real Phase 1-2 artifacts have not been generated yet.",
)
def test_real_phase1_and_phase2_artifacts() -> None:
    """Validate real generated cleaned_koi.parquet and Phase 2 split/preprocessor artifacts."""
    cleaned = pd.read_parquet(config.DATA_INTERIM / "cleaned_koi.parquet")
    feature_names = json.loads((config.PREPROC_DIR / "feature_names.json").read_text(encoding="utf-8"))
    assert set(cleaned["target"].unique()) == {0, 1, 2}
    for col in feature_names:
        assert not any(col.startswith(p) for p in FORBIDDEN_LEAK_PREFIXES), f"Leakage col in cleaned: {col}"

    npz = np.load(config.DATA_PROCESSED / "splits_arrays.npz", allow_pickle=False)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(npz[f"{a}_kepoi"]).isdisjoint(set(npz[f"{b}_kepoi"]))
        assert set(npz[f"{a}_kepid"]).isdisjoint(set(npz[f"{b}_kepid"]))

    y_all = np.concatenate([npz["y_train"], npz["y_val"], npz["y_test"]])
    full_ratios = np.bincount(y_all, minlength=3) / len(y_all)
    for sp in ("val", "test"):
        sp_ratios = np.bincount(npz[f"y_{sp}"], minlength=3) / len(npz[f"y_{sp}"])
        assert float(np.max(np.abs(sp_ratios - full_ratios)) * 100.0) <= 1.0

    imputer = joblib.load(config.PREPROC_DIR / "imputer.joblib")
    scaler = joblib.load(config.PREPROC_DIR / "scaler.joblib")
    stats = json.loads((config.PREPROC_DIR / "train_stats.json").read_text(encoding="utf-8"))
    assert np.allclose(imputer.statistics_, [stats["imputer_medians"][f] for f in feature_names])
    assert np.allclose(scaler.mean_, [stats["scaler_means"][f] for f in feature_names])
