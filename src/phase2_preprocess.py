"""Phase 2: Host-star (kepid) grouped stratified 70/15/15 split, train-only preprocessing, and SMOTE."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import config
from src.phase1_eda import CLASS_LABELS, DISPOSITION_MAP

logger = logging.getLogger(__name__)

SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
N_CLASSES = 3


def grouped_stratified_split(
    df: pd.DataFrame,
    group_col: str = "kepid",
    target_col: str = "target",
    ratios: tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = config.SEED,
) -> dict[str, np.ndarray]:
    """Assign rows to train/val/test preserving group boundaries and overall class ratios."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    y_all = df[target_col].to_numpy(dtype=int)
    groups_raw = df[group_col].to_numpy()
    unique_groups, group_inv = np.unique(groups_raw, return_inverse=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_groups))
    group_indices: list[np.ndarray] = [np.where(group_inv == g)[0] for g in perm]
    group_indices.sort(key=lambda idx: len(idx), reverse=True)

    total_counts = np.bincount(y_all, minlength=N_CLASSES).astype(float)
    target_counts = np.outer(np.asarray(ratios, dtype=float), total_counts)
    split_counts = np.zeros((3, N_CLASSES), dtype=float)
    assigned: list[list[int]] = [[], [], []]

    denom = np.maximum(target_counts, 1.0)
    for row_idx in group_indices:
        vec = np.bincount(y_all[row_idx], minlength=N_CLASSES).astype(float)
        best_s = 0
        best_delta = float("inf")
        for s in range(3):
            before = np.sum(((split_counts[s] - target_counts[s]) ** 2) / denom[s])
            after = np.sum(((split_counts[s] + vec - target_counts[s]) ** 2) / denom[s])
            delta = float(after - before)
            if delta < best_delta:
                best_delta = delta
                best_s = s
        split_counts[best_s] += vec
        assigned[best_s].extend(row_idx.tolist())

    out = {name: np.sort(np.asarray(idxs, dtype=int)) for name, idxs in zip(SPLIT_NAMES, assigned)}
    _validate_grouped_split(df, out, group_col=group_col, target_col=target_col)
    return out


def _validate_grouped_split(
    df: pd.DataFrame,
    split_idx: dict[str, np.ndarray],
    group_col: str,
    target_col: str,
) -> dict[str, float]:
    """Assert zero row/ID/group overlap and check val/test class ratios within 1.0 pp."""
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(split_idx[a]) & set(split_idx[b]):
            raise ValueError(f"Row overlap between {a} and {b}.")
        if set(df.iloc[split_idx[a]][group_col]) & set(df.iloc[split_idx[b]][group_col]):
            raise ValueError(f"{group_col} overlap between {a} and {b}.")
        if "kepoi_name" in df.columns:
            if set(df.iloc[split_idx[a]]["kepoi_name"]) & set(df.iloc[split_idx[b]]["kepoi_name"]):
                raise ValueError(f"kepoi_name overlap between {a} and {b}.")

    full_ratios = np.bincount(df[target_col].to_numpy(dtype=int), minlength=N_CLASSES) / len(df)
    max_diffs: dict[str, float] = {}
    for name in SPLIT_NAMES:
        y_sp = df.iloc[split_idx[name]][target_col].to_numpy(dtype=int)
        sp_ratios = np.bincount(y_sp, minlength=N_CLASSES) / len(y_sp)
        diff_pp = float(np.max(np.abs(sp_ratios - full_ratios)) * 100.0)
        max_diffs[name] = round(diff_pp, 4)
        logger.info("Split %-5s n=%d, max_class_ratio_diff=%.4f pp", name, len(y_sp), diff_pp)
        if name in ("val", "test") and diff_pp > 1.0:
            logger.warning("Split %s class ratio diff %.4f pp exceeds 1.0 pp target.", name, diff_pp)
    return max_diffs


def fit_transform_tabular(
    X_train_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_train: np.ndarray,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Fit median imputer, StandardScaler, and SMOTE strictly on train; transform val/test."""
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)
    X_test_imp = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    counts = np.bincount(y_train, minlength=N_CLASSES)
    min_count = int(counts.min())
    if min_count < 2:
        raise ValueError(f"Cannot apply SMOTE when min training class count={min_count} < 2.")
    k_neighbors = min(5, min_count - 1)
    smote = SMOTE(random_state=seed, k_neighbors=k_neighbors)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    logger.info(
        "SMOTE resampled train: %s -> %s (class counts=%s)",
        X_train_scaled.shape,
        X_train_smote.shape,
        np.bincount(y_train_smote).tolist(),
    )
    return {
        "imputer": imputer,
        "scaler": scaler,
        "X_train": X_train_scaled,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
    }


def _save_split_parquets(
    proc_dir: Path,
    feature_names: list[str],
    arrays: dict[str, Any],
    df: pd.DataFrame,
    split_idx: dict[str, np.ndarray],
) -> None:
    """Persist scaled split parquets and row-level split assignment lookup."""
    for name in SPLIT_NAMES:
        idx = split_idx[name]
        sub = pd.DataFrame(arrays[f"X_{name}"], columns=feature_names)
        sub.insert(0, "target", df.iloc[idx]["target"].to_numpy(dtype=int))
        sub.insert(0, "kepid", df.iloc[idx]["kepid"].to_numpy(dtype=int))
        sub.insert(0, "kepoi_name", df.iloc[idx]["kepoi_name"].astype(str).to_numpy())
        sub.to_parquet(proc_dir / f"{name}_scaled.parquet", index=False)

    smote_df = pd.DataFrame(arrays["X_train_smote"], columns=feature_names)
    smote_df.insert(0, "target", arrays["y_train_smote"].astype(int))
    smote_df.to_parquet(proc_dir / "train_smote.parquet", index=False)

    assign_frames = []
    for name in SPLIT_NAMES:
        idx = split_idx[name]
        part = df.iloc[idx][["kepoi_name", "kepid", "target"]].copy()
        part["split"] = name
        assign_frames.append(part)
    pd.concat(assign_frames, ignore_index=True).to_parquet(proc_dir / "split_assignments.parquet", index=False)


def _save_split_npz(
    df: pd.DataFrame,
    split_idx: dict[str, np.ndarray],
    arrays: dict[str, Any],
    preproc_dir: Path,
    proc_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Write split_indices.npz and splits_arrays.npz and return y arrays."""
    y_tr = df.iloc[split_idx["train"]]["target"].to_numpy(dtype=int)
    y_va = df.iloc[split_idx["val"]]["target"].to_numpy(dtype=int)
    y_te = df.iloc[split_idx["test"]]["target"].to_numpy(dtype=int)

    id_payload = {
        "train_kepoi": np.asarray(df.iloc[split_idx["train"]]["kepoi_name"].astype(str).tolist(), dtype=str),
        "val_kepoi": np.asarray(df.iloc[split_idx["val"]]["kepoi_name"].astype(str).tolist(), dtype=str),
        "test_kepoi": np.asarray(df.iloc[split_idx["test"]]["kepoi_name"].astype(str).tolist(), dtype=str),
        "train_kepid": df.iloc[split_idx["train"]]["kepid"].to_numpy(dtype=int),
        "val_kepid": df.iloc[split_idx["val"]]["kepid"].to_numpy(dtype=int),
        "test_kepid": df.iloc[split_idx["test"]]["kepid"].to_numpy(dtype=int),
    }
    np.savez(
        preproc_dir / "split_indices.npz",
        train_idx=split_idx["train"],
        val_idx=split_idx["val"],
        test_idx=split_idx["test"],
        **id_payload,
    )
    np.savez(
        proc_dir / "splits_arrays.npz",
        X_train=arrays["X_train"],
        y_train=y_tr,
        X_train_smote=arrays["X_train_smote"],
        y_train_smote=arrays["y_train_smote"],
        X_val=arrays["X_val"],
        y_val=y_va,
        X_test=arrays["X_test"],
        y_test=y_te,
        **id_payload,
    )
    return y_tr, y_va, y_te


def _save_preprocessing_artifacts(
    df: pd.DataFrame,
    feature_names: list[str],
    split_idx: dict[str, np.ndarray],
    arrays: dict[str, Any],
    preproc_dir: Path,
    proc_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Save imputer, scaler, metadata JSONs, split indices, processed arrays, and summary."""
    preproc_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(arrays["imputer"], preproc_dir / "imputer.joblib")
    joblib.dump(arrays["scaler"], preproc_dir / "scaler.joblib")
    (preproc_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    class_mapping = {
        "name_to_id": DISPOSITION_MAP,
        "id_to_name": {str(k): v for k, v in CLASS_LABELS.items()},
        "confirmed_idx": 0,
    }
    (preproc_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")

    y_tr, y_va, y_te = _save_split_npz(df, split_idx, arrays, preproc_dir, proc_dir)
    _save_split_parquets(proc_dir, feature_names, arrays, df, split_idx)

    stats = _build_stats_summary(df, feature_names, split_idx, arrays, y_tr, y_va, y_te)
    (preproc_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (tables_dir / "phase2_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _build_stats_summary(
    df: pd.DataFrame,
    feature_names: list[str],
    split_idx: dict[str, np.ndarray],
    arrays: dict[str, Any],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    """Build JSON-serializable train-only preprocessor statistics and split summaries."""
    full_ratios = np.bincount(df["target"].to_numpy(dtype=int), minlength=N_CLASSES) / len(df)
    split_ratios: dict[str, dict[str, float]] = {}
    max_diff_pp: dict[str, float] = {}
    for name, y_sp in (("train", y_tr), ("val", y_va), ("test", y_te)):
        r = np.bincount(y_sp, minlength=N_CLASSES) / len(y_sp)
        split_ratios[name] = {CLASS_LABELS[i]: round(float(r[i]), 6) for i in range(N_CLASSES)}
        max_diff_pp[name] = round(float(np.max(np.abs(r - full_ratios)) * 100.0), 4)

    return {
        "n_total": int(len(df)),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "n_train_smote": int(len(arrays["y_train_smote"])),
        "n_features": int(len(feature_names)),
        "train_class_counts": np.bincount(y_tr, minlength=N_CLASSES).tolist(),
        "train_smote_class_counts": np.bincount(arrays["y_train_smote"], minlength=N_CLASSES).tolist(),
        "val_class_counts": np.bincount(y_va, minlength=N_CLASSES).tolist(),
        "test_class_counts": np.bincount(y_te, minlength=N_CLASSES).tolist(),
        "split_class_ratios": split_ratios,
        "max_ratio_diff_pp": max_diff_pp,
        "imputer_medians": {f: float(v) for f, v in zip(feature_names, arrays["imputer"].statistics_)},
        "scaler_means": {f: float(v) for f, v in zip(feature_names, arrays["scaler"].mean_)},
        "scaler_scales": {f: float(v) for f, v in zip(feature_names, arrays["scaler"].scale_)},
    }


def run_phase2(force: bool = False) -> dict[str, Any]:
    """Execute Phase 2 grouped split, train-only imputation/scaling, SMOTE, and persistence."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    arrays_path = config.DATA_PROCESSED / "splits_arrays.npz"
    summary_path = config.TABLES_DIR / "phase2_summary.json"
    required = [
        arrays_path,
        summary_path,
        config.PREPROC_DIR / "imputer.joblib",
        config.PREPROC_DIR / "scaler.joblib",
        config.PREPROC_DIR / "split_indices.npz",
    ]
    if not force and all(p.exists() for p in required):
        logger.info("Phase 2 outputs already exist; skipping (use --force to regenerate).")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    df = pd.read_parquet(config.DATA_INTERIM / "cleaned_koi.parquet")
    feature_names: list[str] = json.loads((config.PREPROC_DIR / "feature_names.json").read_text(encoding="utf-8"))

    split_idx = grouped_stratified_split(df, group_col="kepid", target_col="target", seed=config.SEED)
    X_all = df[feature_names].to_numpy(dtype=float)
    y_all = df["target"].to_numpy(dtype=int)

    arrays = fit_transform_tabular(
        X_all[split_idx["train"]],
        X_all[split_idx["val"]],
        X_all[split_idx["test"]],
        y_all[split_idx["train"]],
        seed=config.SEED,
    )
    stats = _save_preprocessing_artifacts(
        df, feature_names, split_idx, arrays, config.PREPROC_DIR, config.DATA_PROCESSED, config.TABLES_DIR
    )
    logger.info("Phase 2 complete: train=%d (SMOTE=%d), val=%d, test=%d", stats["n_train"], stats["n_train_smote"], stats["n_val"], stats["n_test"])
    return stats
