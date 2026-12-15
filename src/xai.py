"""Phase 7 Dual-Layer Explainable AI: TreeSHAP (tabular + fused) and 1D CNN Grad-CAM/saliency."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import config
from src.plotting import configure_plot_style, save_figure

logger = logging.getLogger(__name__)

_ASTROPHYSICS_RULES: tuple[tuple[tuple[str, ...], str, str, bool], ...] = (
    (
        ("koi_depth", "tce_depth", "tran_depth", "depth"),
        "Transit Geometry & Signal",
        "Fractional flux drop (Rp/R*)^2; separates planetary transits from deep eclipsing binaries",
        True,
    ),
    (
        ("model_snr", "koi_model_snr", "max_mult_ev", "max_sngle_ev", "snr", "mes", "ses"),
        "Detection Significance",
        "Transit signal-to-noise / event statistic; separates coherent transits from noise",
        True,
    ),
    (
        ("koi_period", "tce_period", "pl_orbper", "period"),
        "Orbital Kinematics",
        "Orbital period; constrains Keplerian geometry and periodic transit repeatability",
        True,
    ),
    (
        ("koi_duration", "tce_duration", "trandur", "duration"),
        "Transit Geometry & Signal",
        "Transit chord duration; flags V-shaped grazing or stellar eclipsing-binary durations",
        True,
    ),
    (
        ("koi_impact", "tce_impact", "impact"),
        "Transit Geometry & Signal",
        "Impact parameter b; distinguishes central planetary transits from grazing binaries",
        True,
    ),
    (
        ("koi_prad", "tce_prad", "pl_rade", "prad"),
        "Planetary Properties",
        "Inferred planet radius; large radii (> ~20 R_earth) indicate stellar false positives",
        True,
    ),
    (
        ("koi_teq", "pl_eqt", "teq", "koi_insol", "pl_insol", "insol"),
        "Planetary Irradiation",
        "Equilibrium temperature / insolation flux; characterizes orbital heating regime",
        True,
    ),
    (
        ("koi_steff", "st_teff", "steff", "teff", "koi_slogg", "slogg", "koi_srad", "srad", "smass", "smet", "kepmag", "tmag"),
        "Host Star Properties",
        "Host star Teff / log(g) / R* / magnitude; sets stellar baseline for radius and dilution",
        True,
    ),
    (
        ("fpflag", "oesig", "odd_even", "centroid", "fwm_", "dicco_", "prf_", "boot_fap"),
        "Vetting & Centroid Diagnostics",
        "Odd-even / centroid / false-positive diagnostic; detects blended eclipsing binaries",
        True,
    ),
    (
        ("num_transits", "ror", "dor", "ingress"),
        "Transit Geometry & Signal",
        "Transit multiplicity / Rp/R* / a/R* geometric consistency",
        True,
    ),
    (
        ("cnn-embedding", "emb_"),
        "Learned Light-Curve Morphology",
        "1D CNN phase-folded transit morphology representation (U/V-shape, ingress/egress)",
        True,
    ),
    (
        ("ra", "dec", "time0", "epoch", "kepid", "rowid", "tce_plnt_num", "random_noise"),
        "Auxiliary / Positional Metadata",
        "Sky coordinate, ephemeris zero-point, or non-physical metadata",
        False,
    ),
)

_TOKEN_ONLY_PATTERNS = {"ra", "dec", "mes", "ses", "ror", "dor", "snr"}


def _extract_confirmed_shap(
    raw_shap: Any,
    confirmed_idx: int,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Normalize shap 0.45 TreeExplainer outputs (list or 3D/2D array) to shape (N, F)."""
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values

    if isinstance(raw_shap, (list, tuple)):
        if confirmed_idx >= len(raw_shap):
            raise IndexError(f"confirmed_idx={confirmed_idx} out of range for {len(raw_shap)} classes.")
        arr = np.asarray(raw_shap[confirmed_idx], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            if confirmed_idx >= arr.shape[2]:
                raise IndexError(f"confirmed_idx={confirmed_idx} out of range for shape {arr.shape}.")
            arr = arr[:, :, confirmed_idx]
        elif arr.ndim != 2:
            raise ValueError(f"Unexpected SHAP array shape {arr.shape}")

    if arr.shape != (n_samples, n_features):
        raise ValueError(f"Expected SHAP matrix shape {(n_samples, n_features)}, got {arr.shape}")
    return arr


def _build_importance_df(shap_matrix: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Compute sorted mean(|SHAP|) importance table with 1-based ranks and share %."""
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    total = float(np.sum(mean_abs))
    df = pd.DataFrame({"feature": list(feature_names), "mean_abs_shap": mean_abs.astype(float)})
    df = df.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1, dtype=int))
    df["importance_share_pct"] = (df["mean_abs_shap"] / total * 100.0) if total > 0.0 else 0.0
    return df


def compute_shap_tree_explanations(
    model: Any,
    X_sample: np.ndarray | pd.DataFrame,
    feature_names: list[str],
    confirmed_idx: int = 0,
    max_samples: int = 1000,
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Compute deterministic TreeSHAP explanations for the Confirmed class."""
    X_arr = np.asarray(X_sample, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"X_sample must be 2D, got shape {X_arr.shape}.")
    if X_arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X_sample has {X_arr.shape[1]} cols, "
            f"feature_names has {len(feature_names)}."
        )

    if len(X_arr) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X_arr), size=max_samples, replace=False))
        X_sub = X_arr[idx].copy()
    else:
        X_sub = X_arr.copy()

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sub)
    shap_confirmed = _extract_confirmed_shap(raw_shap, confirmed_idx, X_sub.shape[0], X_sub.shape[1])
    importance_df = _build_importance_df(shap_confirmed, feature_names)
    logger.info(
        "Computed TreeSHAP on %d samples x %d features (top=%s)",
        X_sub.shape[0],
        X_sub.shape[1],
        importance_df.iloc[0]["feature"] if not importance_df.empty else "none",
    )
    return shap_confirmed, X_sub, importance_df


def _plot_shap_summary(
    shap_confirmed: np.ndarray,
    X_sub: np.ndarray,
    feature_names: list[str],
    plot_type: str,
    stem: str,
) -> tuple[Path, Path]:
    """Render a SHAP beeswarm or bar summary plot and save at 300 DPI."""
    configure_plot_style()
    plt.close("all")
    plt.figure(figsize=(8.5, 6.0))
    shap.summary_plot(
        shap_confirmed,
        X_sub,
        feature_names=feature_names,
        plot_type=plot_type,
        max_display=min(20, len(feature_names)),
        show=False,
    )
    fig = plt.gcf()
    label = "Beeswarm" if plot_type == "dot" else "Mean |SHAP| Importance"
    fig.suptitle(f"SHAP Summary ({label}) — Confirmed Class", y=1.02)
    fig.tight_layout()
    return save_figure(fig, stem)


def _plot_single_dependence(
    ax: plt.Axes,
    feat_idx: int,
    shap_confirmed: np.ndarray,
    X_sub: np.ndarray,
    feature_names: list[str],
) -> None:
    """Plot SHAP dependence on a target axis, falling back to scatter on degenerate inputs."""
    feat_name = feature_names[feat_idx]
    try:
        shap.dependence_plot(
            feat_idx,
            shap_confirmed,
            X_sub,
            feature_names=feature_names,
            interaction_index="auto",
            ax=ax,
            show=False,
        )
    except Exception as exc:
        logger.warning("shap.dependence_plot fallback for %s (%s)", feat_name, exc)
        ax.scatter(X_sub[:, feat_idx], shap_confirmed[:, feat_idx], s=14, alpha=0.7)
        ax.set_xlabel(feat_name)
        ax.set_ylabel("SHAP value")
    ax.set_title(feat_name)


def plot_shap_suite(
    shap_confirmed: np.ndarray,
    X_sub: np.ndarray,
    feature_names: list[str],
    prefix: str,
    top_k_dep: int = 5,
) -> dict[str, tuple[Path, Path]]:
    """Save 300-DPI beeswarm, bar importance, and top-k 2x3 dependence plots."""
    beeswarm_paths = _plot_shap_summary(
        shap_confirmed, X_sub, feature_names, "dot", f"{prefix}_shap_beeswarm"
    )
    bar_paths = _plot_shap_summary(
        shap_confirmed, X_sub, feature_names, "bar", f"{prefix}_shap_bar"
    )

    mean_abs = np.mean(np.abs(shap_confirmed), axis=0)
    k = min(max(1, top_k_dep), len(feature_names))
    top_indices = np.argsort(-mean_abs, kind="mergesort")[:k]

    configure_plot_style()
    ncols = 3 if k > 1 else 1
    nrows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, feat_idx in zip(axes_flat, top_indices):
        _plot_single_dependence(ax, int(feat_idx), shap_confirmed, X_sub, feature_names)
    for ax in axes_flat[k:]:
        ax.axis("off")

    fig.suptitle(f"SHAP Dependence Plots (Top {k}, Confirmed Class)", y=1.01)
    fig.tight_layout()
    dep_paths = save_figure(fig, f"{prefix}_shap_dependence_top{k}")
    return {"beeswarm": beeswarm_paths, "bar": bar_paths, "dependence": dep_paths}


def _plot_collapsed_importance(
    collapsed_df: pd.DataFrame,
    stem: str,
    top_n: int,
) -> tuple[Path, Path]:
    """Plot horizontal bar chart of collapsed tabular features vs. CNN-embedding group."""
    configure_plot_style()
    plot_df = collapsed_df.head(top_n).iloc[::-1]
    colors = [
        "#d97706" if "CNN-embedding" in str(feat) else "#2563eb"
        for feat in plot_df["feature"]
    ]
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, 0.36 * len(plot_df) + 1.2)))
    bars = ax.barh(plot_df["feature"], plot_df["importance_share_pct"], color=colors)
    ax.set_xlabel("Share of Total Mean |SHAP| Importance (%)")
    ax.set_title("Queue-XGBoost Collapsed Feature Importance (CNN-Embedding vs. Tabular)")
    for bar, share in zip(bars, plot_df["importance_share_pct"]):
        ax.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2.0,
            f"{share:.1f}%",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0.0, max(5.0, float(plot_df["importance_share_pct"].max()) * 1.18))
    fig.tight_layout()
    return save_figure(fig, stem)


def summarize_queue_embedding_share(
    importance_df: pd.DataFrame,
    emb_prefix: str = "emb_",
    stem: str = "phase7_queue_collapsed_importance",
    top_n: int = 15,
    plot: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Collapse `emb_*` rows into one CNN-embedding group and recompute ranks/shares."""
    if "feature" not in importance_df.columns or "mean_abs_shap" not in importance_df.columns:
        raise ValueError("importance_df must contain 'feature' and 'mean_abs_shap' columns.")

    df = importance_df[["feature", "mean_abs_shap"]].copy()
    df["feature"] = df["feature"].astype(str)
    df["mean_abs_shap"] = df["mean_abs_shap"].astype(float)

    emb_mask = df["feature"].str.startswith(emb_prefix)
    n_emb = int(emb_mask.sum())
    tabular_df = df.loc[~emb_mask].copy()

    emb_label = "CNN-embedding (64-d total)"
    if n_emb > 0:
        emb_sum = float(df.loc[emb_mask, "mean_abs_shap"].sum())
        emb_row = pd.DataFrame([{"feature": emb_label, "mean_abs_shap": emb_sum}])
        collapsed = pd.concat([tabular_df, emb_row], ignore_index=True)
    else:
        collapsed = tabular_df.reset_index(drop=True)

    collapsed = collapsed.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    collapsed.insert(0, "rank", np.arange(1, len(collapsed) + 1, dtype=int))
    total_imp = float(collapsed["mean_abs_shap"].sum())
    collapsed["importance_share_pct"] = (
        (collapsed["mean_abs_shap"] / total_imp * 100.0) if total_imp > 0.0 else 0.0
    )

    emb_rows = collapsed.loc[collapsed["feature"] == emb_label, "importance_share_pct"]
    cnn_emb_share_pct = float(emb_rows.iloc[0]) if not emb_rows.empty else 0.0
    logger.info("Collapsed %d '%s*' dims -> %.2f%% share", n_emb, emb_prefix, cnn_emb_share_pct)

    if plot and not collapsed.empty:
        _plot_collapsed_importance(collapsed, stem=stem, top_n=top_n)
    return collapsed, cnn_emb_share_pct


def _select_gradcam_samples(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
    per_class: int = 2,
    sample_indices: Sequence[int] | None = None,
) -> list[int]:
    """Select 2 samples per class, preferring high-confidence correct predictions."""
    if sample_indices is not None:
        return [int(i) for i in sample_indices]

    y_pred = np.argmax(y_prob, axis=1)
    selected: list[int] = []
    for cls_idx in range(n_classes):
        cls_indices = np.where(y_true == cls_idx)[0]
        if len(cls_indices) == 0:
            continue
        correct = cls_indices[y_pred[cls_indices] == cls_idx]
        correct_sorted = correct[np.argsort(-y_prob[correct, cls_idx], kind="mergesort")]
        chosen = list(correct_sorted[:per_class])
        if len(chosen) < per_class:
            remaining = [i for i in cls_indices if i not in chosen]
            chosen.extend(remaining[: per_class - len(chosen)])
        selected.extend(int(i) for i in chosen)
    return selected


def _plot_gradcam_panel(
    ax: plt.Axes,
    curve: np.ndarray,
    heatmap: np.ndarray,
    title: str,
) -> Any:
    """Plot a single phase-folded light curve overlaid with a [0, 1] attribution heatmap."""
    phase = np.linspace(-0.5, 0.5, num=len(curve))
    y_min, y_max = float(np.min(curve)), float(np.max(curve))
    pad = 0.08 * (y_max - y_min) if y_max > y_min else 0.05
    y_lo, y_hi = y_min - pad, y_max + pad

    im = ax.imshow(
        heatmap[np.newaxis, :],
        aspect="auto",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        alpha=0.55,
        extent=[phase[0], phase[-1], y_lo, y_hi],
        origin="lower",
        zorder=1,
    )
    ax.plot(phase, curve, color="#111827", linewidth=1.1, zorder=3)
    ax.set_ylim(y_lo, y_hi)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Normalized Flux")
    return im


def plot_cnn_gradcam_grid(
    model: Any,
    X_curves: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    sample_indices: Sequence[int] | None = None,
    stem: str = "phase7_cnn_gradcam",
) -> list[dict[str, Any]]:
    """Plot a 3x2 grid of 1D Grad-CAM (or saliency fallback) overlays on 6 light curves."""
    from src.cnn_model import compute_gradcam_or_saliency_1d

    X_arr = np.asarray(X_curves, dtype=np.float32)
    curves_2d = X_arr[:, :, 0] if X_arr.ndim == 3 else X_arr
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = np.argmax(y_prob_arr, axis=1)

    indices = _select_gradcam_samples(y_true_arr, y_prob_arr, len(class_names), 2, sample_indices)
    configure_plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 9.2), sharex=True, layout="constrained")
    axes_flat = axes.ravel()

    records: list[dict[str, Any]] = []
    last_im = None
    for ax, idx in zip(axes_flat, indices):
        true_cls = int(y_true_arr[idx])
        pred_cls = int(y_pred_arr[idx])
        conf = float(y_prob_arr[idx, pred_cls])
        heatmap, method_used = compute_gradcam_or_saliency_1d(model, X_arr[idx], target_class=pred_cls)
        tag = "Grad-CAM" if method_used == "gradcam" else "Saliency fallback"
        title = f"True: {class_names[true_cls]} | Pred: {class_names[pred_cls]} (p={conf:.2f}) [{tag}]"
        last_im = _plot_gradcam_panel(ax, curves_2d[idx], heatmap, title)
        records.append({
            "sample_index": idx,
            "class": class_names[true_cls],
            "true_label": class_names[true_cls],
            "pred_label": class_names[pred_cls],
            "confidence": conf,
            "method_used": method_used,
        })

    for ax in axes_flat[len(indices):]:
        ax.axis("off")
    for ax in axes[2, :]:
        ax.set_xlabel("Orbital Phase (Folded)")
    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label="Attribution [0, 1]")
    fig.suptitle("1D CNN Light-Curve Attribution (Grad-CAM / Saliency)")
    save_figure(fig, stem)
    logger.info("Saved 1D CNN attribution grid (%d samples; methods=%s)", len(records), {r["method_used"] for r in records})
    return records


def _pattern_matches(low: str, pattern: str) -> bool:
    """Match long substrings directly and short tokens on underscore/string boundaries."""
    if pattern in _TOKEN_ONLY_PATTERNS:
        return bool(re.search(rf"(?:^|_){re.escape(pattern)}(?:$|_|\d)", low))
    return pattern in low


def _match_astrophysical_role(feature_name: str) -> tuple[str, str, bool]:
    """Match a catalog/embedding feature name to its astrophysical role and physical prior."""
    low = feature_name.lower().strip()
    for patterns, category, role, is_physical in _ASTROPHYSICS_RULES:
        if any(_pattern_matches(low, pat) for pat in patterns):
            return category, role, is_physical
    return (
        "Auxiliary Catalog Feature",
        "Catalog or engineered descriptor without a primary transit-physics prior",
        False,
    )


def build_xai_vs_astrophysics_table(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Compare computed top-N SHAP feature ranks against astrophysical expectations."""
    if "feature" not in importance_df.columns or "mean_abs_shap" not in importance_df.columns:
        raise ValueError("importance_df must contain 'feature' and 'mean_abs_shap' columns.")

    df = importance_df[["feature", "mean_abs_shap"]].copy()
    df["feature"] = df["feature"].astype(str)
    df["mean_abs_shap"] = df["mean_abs_shap"].astype(float)
    df = df.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    df["shap_rank"] = np.arange(1, len(df) + 1, dtype=int)
    total_imp = float(df["mean_abs_shap"].sum())
    df["importance_share_pct"] = (df["mean_abs_shap"] / total_imp * 100.0) if total_imp > 0.0 else 0.0

    rows: list[dict[str, Any]] = []
    for row in df.head(top_n).itertuples(index=False):
        category, role, is_physical = _match_astrophysical_role(row.feature)
        agrees = bool(is_physical and row.mean_abs_shap > 0.0)
        rows.append({
            "shap_rank": int(row.shap_rank),
            "feature": row.feature,
            "mean_abs_shap": float(row.mean_abs_shap),
            "importance_share_pct": float(row.importance_share_pct),
            "astrophysical_category": category,
            "expected_physical_role": role,
            "agrees_with_astrophysics": agrees,
        })

    out_df = pd.DataFrame(rows)
    target = out_path or (config.TABLES_DIR / "xai_vs_astrophysics.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(target, index=False)
    logger.info("Saved XAI vs astrophysics comparison (%d rows) -> %s", len(out_df), target)
    return out_df
