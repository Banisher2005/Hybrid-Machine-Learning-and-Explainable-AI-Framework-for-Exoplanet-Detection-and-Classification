"""Phase 1: Data loading, schema validation, leakage audit, and exploratory data analysis."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

import config
from src.plotting import configure_plot_style, save_figure

logger = logging.getLogger(__name__)

DISPOSITION_MAP: dict[str, int] = {
    "CONFIRMED": 0,
    "CANDIDATE": 1,
    "FALSE POSITIVE": 2,
}
CLASS_LABELS: dict[int, str] = {
    0: "Confirmed",
    1: "Candidate",
    2: "False Positive",
}
EXPLICIT_LEAKAGE_COLS: dict[str, tuple[str, str]] = {
    "koi_pdisposition": ("vetting_disposition", "Preliminary Robovetter disposition derived from vetting"),
    "koi_score": ("vetting_score", "Robovetter disposition score (post-vetting leakage)"),
    "koi_fpflag_nt": ("vetting_fpflag", "NASA Kepler false-positive flag: not transit-like"),
    "koi_fpflag_ss": ("vetting_fpflag", "NASA Kepler false-positive flag: stellar eclipse"),
    "koi_fpflag_co": ("vetting_fpflag", "NASA Kepler false-positive flag: centroid offset"),
    "koi_fpflag_ec": ("vetting_fpflag", "NASA Kepler false-positive flag: ephemeris match"),
    "fpp_prob": ("vespa_vetting", "Vespa false-positive probability vetting output"),
    "fpp_score": ("vespa_vetting", "Vespa vetting score"),
    "fpp_prob_heb": ("vespa_vetting", "Vespa hierarchical eclipsing binary probability"),
    "fpp_prob_ueb": ("vespa_vetting", "Vespa background/undiluted eclipsing binary probability"),
    "fpp_prob_beb": ("vespa_vetting", "Vespa blended eclipsing binary probability"),
    "fpp_prob_heb_dbl": ("vespa_vetting", "Vespa double-period HEB probability"),
    "fpp_prob_ueb_dbl": ("vespa_vetting", "Vespa double-period UEB probability"),
    "fpp_prob_beb_dbl": ("vespa_vetting", "Vespa double-period BEB probability"),
    "fpp_spec_occrate": ("vespa_vetting", "Vespa specific occurrence rate vetting prior"),
    "fpp_secthresh": ("vespa_vetting", "Vespa secondary eclipse threshold"),
    "fpp_maxrad": ("vespa_vetting", "Vespa maximum exclusion radius"),
    "pl_name": ("post_label_confirmed", "Confirmed-planet name (non-null only for CONFIRMED)"),
    "ra_confirmed": ("post_label_confirmed", "Confirmed-table RA (non-null only for CONFIRMED)"),
    "dec_confirmed": ("post_label_confirmed", "Confirmed-table Dec (non-null only for CONFIRMED)"),
}
ID_AND_METADATA_COLS: set[str] = {
    "kepoi_name",
    "kepid",
    "koi_disposition",
    "koi_tce_delivname",
    "fpp_delivname",
}
INDEX_EXPORT_COLS: list[str] = [
    "kepoi_name",
    "kepid",
    "target",
    "disposition_label",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
]
KEY_PLOT_FEATURES: list[tuple[str, str, bool]] = [
    ("koi_period", "log10(Period [days])", True),
    ("koi_depth", "log10(Transit Depth [ppm])", True),
    ("koi_model_snr", "log10(Model SNR)", True),
    ("koi_duration", "Transit Duration [hr]", False),
    ("koi_prad", "log10(Planet Radius [R_earth])", True),
    ("koi_steff", "Stellar Teff [K]", False),
]


def load_and_merge_catalog(
    superdataset_path: Path | None = None,
    cumulative_path: Path | None = None,
) -> tuple[pd.DataFrame, int]:
    """Load superdataset CSV, deduplicate on kepoi_name, and join kepid from cumulative.csv."""
    super_csv = superdataset_path or (config.SUPERDATASET_DIR / "merged_exoplanet_superdataset.csv")
    cum_csv = cumulative_path or (config.SUPERDATASET_DIR / "cumulative.csv")

    raw_df = pd.read_csv(super_csv)
    n_rows_raw = len(raw_df)
    dedup_df = raw_df.drop_duplicates(subset=["kepoi_name"], keep="first").reset_index(drop=True)
    logger.info("Loaded %s: %d raw rows -> %d unique kepoi_name rows", super_csv.name, n_rows_raw, len(dedup_df))

    cum_df = pd.read_csv(cum_csv, comment="#")
    cum_keys = cum_df[["kepoi_name", "kepid"]].drop_duplicates(subset=["kepoi_name"], keep="first")
    merged = dedup_df.merge(cum_keys, on="kepoi_name", how="left")

    n_missing_kepid = int(merged["kepid"].isna().sum())
    if n_missing_kepid > 0:
        logger.warning("Dropping %d rows with missing kepid after cumulative.csv join.", n_missing_kepid)
        merged = merged[merged["kepid"].notna()].reset_index(drop=True)
    merged["kepid"] = merged["kepid"].astype(int)

    valid_disp = merged["koi_disposition"].isin(DISPOSITION_MAP)
    if not valid_disp.all():
        n_bad = int((~valid_disp).sum())
        logger.warning("Dropping %d rows with unmapped koi_disposition.", n_bad)
        merged = merged[valid_disp].reset_index(drop=True)

    merged["target"] = merged["koi_disposition"].map(DISPOSITION_MAP).astype(int)
    merged["disposition_label"] = merged["target"].map(CLASS_LABELS)
    logger.info("Merged catalog shape=%s, unique kepid=%d", merged.shape, merged["kepid"].nunique())
    return merged, n_rows_raw


def compute_max_ovr_auc(series: pd.Series, target: pd.Series) -> float:
    """Compute maximum one-vs-rest single-feature ROC-AUC across all 3 target classes."""
    if not pd.api.types.is_numeric_dtype(series):
        return float("nan")
    valid = series.notna() & target.notna()
    if int(valid.sum()) < 20:
        return float("nan")
    vals = series[valid].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or len(np.unique(vals)) < 2:
        return float("nan")
    y_valid = target[valid].to_numpy(dtype=int)
    aucs: list[float] = []
    for cls_id in (0, 1, 2):
        y_bin = (y_valid == cls_id).astype(int)
        if y_bin.min() == y_bin.max():
            continue
        auc = float(roc_auc_score(y_bin, vals))
        aucs.append(max(auc, 1.0 - auc))
    return max(aucs) if aucs else float("nan")


def audit_and_filter_features(
    df: pd.DataFrame,
    missing_thresh: float = 0.60,
    auc_thresh: float = 0.85,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Filter columns for leakage, missingness, constants, and metadata; return audit & report."""
    excluded_cols = {"target", "disposition_label"}
    candidate_cols = [c for c in df.columns if c not in excluded_cols]
    target = df["target"]
    audit_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    kept_features: list[str] = []

    for col in candidate_cols:
        miss_frac = float(df[col].isna().mean())
        miss_pct = round(miss_frac * 100.0, 4)
        max_auc = compute_max_ovr_auc(df[col], target)
        drop_reason, drop_cat = _classify_drop(col, df[col], miss_frac, max_auc, missing_thresh, auc_thresh)
        if drop_reason is not None and drop_cat is not None:
            audit_rows.append({
                "column": col,
                "reason": drop_reason,
                "category": drop_cat,
                "missing_pct": miss_pct,
                "max_ovr_auc": round(max_auc, 6) if np.isfinite(max_auc) else np.nan,
            })
        else:
            kept_features.append(col)
        missing_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "n_missing": int(df[col].isna().sum()),
            "missing_pct": miss_pct,
            "retained": drop_reason is None,
        })

    audit_df = pd.DataFrame(audit_rows)
    missing_df = pd.DataFrame(missing_rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)
    logger.info("Feature audit complete: kept=%d, dropped=%d", len(kept_features), len(audit_df))
    return kept_features, audit_df, missing_df


def _classify_drop(
    col: str,
    series: pd.Series,
    miss_frac: float,
    max_auc: float,
    missing_thresh: float,
    auc_thresh: float,
) -> tuple[str | None, str | None]:
    """Return (reason, category) if a column should be dropped, else (None, None)."""
    if col in EXPLICIT_LEAKAGE_COLS:
        cat, reason = EXPLICIT_LEAKAGE_COLS[col]
        return reason, cat
    if col in ID_AND_METADATA_COLS:
        return "Identifier, target label, or pipeline delivery metadata", "id_or_metadata"
    if miss_frac > missing_thresh:
        return f"Missingness {miss_frac * 100:.1f}% exceeds {missing_thresh * 100:.0f}% threshold", "missing_gt_60pct"
    if not pd.api.types.is_numeric_dtype(series):
        return f"Non-numeric dtype ({series.dtype})", "non_numeric"
    if series.dropna().nunique() <= 1:
        return "Constant or all-null numeric column", "constant_column"
    if np.isfinite(max_auc) and max_auc > auc_thresh:
        return f"Automated leakage check: max single-feature OVR AUC={max_auc:.4f} > {auc_thresh:.2f}", "automated_auc_leakage"
    return None, None


def compute_eda_tables(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute class distribution table and top-20 target-correlated features table."""
    total = len(df)
    cls_rows: list[dict[str, Any]] = []
    for raw_name, cls_id in DISPOSITION_MAP.items():
        cnt = int((df["target"] == cls_id).sum())
        cls_rows.append({
            "target": cls_id,
            "disposition_raw": raw_name,
            "disposition_label": CLASS_LABELS[cls_id],
            "count": cnt,
            "percentage": round(cnt / total * 100.0, 4) if total else 0.0,
        })
    class_df = pd.DataFrame(cls_rows)

    corr_rows: list[dict[str, Any]] = []
    y_num = df["target"].astype(float)
    for col in features:
        s = df[col].astype(float)
        pearson_r = float(s.corr(y_num, method="pearson"))
        spearman_r = float(s.corr(y_num, method="spearman"))
        if np.isfinite(pearson_r):
            corr_rows.append({
                "feature": col,
                "pearson_corr_with_target": pearson_r,
                "abs_pearson_corr": abs(pearson_r),
                "spearman_corr_with_target": spearman_r,
            })
    top20_df = (
        pd.DataFrame(corr_rows)
        .sort_values("abs_pearson_corr", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    return class_df, top20_df


def plot_class_distribution(class_df: pd.DataFrame, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Plot bar chart of class counts and percentages at 300 DPI."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    palette = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax.bar(class_df["disposition_label"], class_df["count"], color=palette, edgecolor="black", linewidth=0.6)
    for bar, (_, row) in zip(bars, class_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(class_df["count"]) * 0.015,
            f"{int(row['count']):,}\n({row['percentage']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_title("Kepler KOI Disposition Class Distribution (Deduplicated)")
    ax.set_xlabel("Exoplanet Disposition Class")
    ax.set_ylabel("Number of KOIs")
    ax.set_ylim(0, max(class_df["count"]) * 1.16)
    fig.tight_layout()
    return save_figure(fig, "phase1_class_distribution", out_dir=out_dir)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    top_features: list[str],
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Plot Pearson correlation heatmap of top correlated features plus target."""
    configure_plot_style()
    cols = list(top_features[:20]) + ["target"]
    corr = df[cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(12.0, 9.8))
    sns.heatmap(corr, cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.3, ax=ax)
    ax.set_title("Pearson Correlation Heatmap: Top-20 Features & Target")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return save_figure(fig, "phase1_correlation_heatmap", out_dir=out_dir)


def plot_key_feature_distributions(df: pd.DataFrame, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Plot class-conditional KDE/histogram distributions for key astrophysical features."""
    configure_plot_style()
    available = [(c, lbl, use_log) for c, lbl, use_log in KEY_PLOT_FEATURES if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))
    colors = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728"}
    for ax, (col, xlabel, use_log) in zip(axes.ravel(), available):
        for cls_id, label in CLASS_LABELS.items():
            vals = df.loc[df["target"] == cls_id, col].dropna().to_numpy(dtype=float)
            if use_log:
                vals = np.log10(vals[vals > 0])
            if len(vals) < 10:
                continue
            lo, hi = np.percentile(vals, [1.0, 99.0])
            clipped = vals[(vals >= lo) & (vals <= hi)]
            sns.kdeplot(clipped, ax=ax, label=label, color=colors[cls_id], linewidth=1.6, fill=False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(col)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Class-Conditional Distributions of Key Astrophysical Features", y=1.05, fontsize=13)
    fig.tight_layout()
    return save_figure(fig, "phase1_key_feature_distributions", out_dir=out_dir)


def _outputs_exist(paths: list[Path]) -> bool:
    """Return True if all required Phase 1 output files already exist."""
    return all(p.exists() for p in paths)


def run_phase1(force: bool = False) -> dict[str, Any]:
    """Execute Phase 1 EDA, leakage audit, table/figure export, and interim parquet writes."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    cleaned_path = config.DATA_INTERIM / "cleaned_koi.parquet"
    index_path = config.DATA_INTERIM / "koi_index.parquet"
    feat_path = config.PREPROC_DIR / "feature_names.json"
    summary_path = config.TABLES_DIR / "phase1_summary.json"
    audit_path = config.TABLES_DIR / "leakage_audit.csv"
    required = [cleaned_path, index_path, feat_path, summary_path, audit_path]

    if not force and _outputs_exist(required):
        logger.info("Phase 1 outputs already exist; skipping (use --force to regenerate).")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    df, n_rows_raw = load_and_merge_catalog()
    kept_features, audit_df, missing_df = audit_and_filter_features(df)
    class_df, top20_df = compute_eda_tables(df, kept_features)

    audit_df.to_csv(audit_path, index=False)
    class_df.to_csv(config.TABLES_DIR / "phase1_class_distribution.csv", index=False)
    missing_df.to_csv(config.TABLES_DIR / "phase1_missing_report.csv", index=False)
    top20_df.to_csv(config.TABLES_DIR / "phase1_top20_correlations.csv", index=False)

    plot_class_distribution(class_df)
    plot_correlation_heatmap(df, top20_df["feature"].tolist())
    plot_key_feature_distributions(df)

    cleaned_cols = ["kepoi_name", "kepid", "target", "disposition_label"] + kept_features
    df[cleaned_cols].to_parquet(cleaned_path, index=False)
    idx_cols = [c for c in INDEX_EXPORT_COLS if c in df.columns]
    df[idx_cols].to_parquet(index_path, index=False)
    feat_path.write_text(json.dumps(kept_features, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "n_rows_raw": int(n_rows_raw),
        "n_rows_dedup": int(len(df)),
        "n_rows_clean": int(len(df)),
        "n_unique_kepid": int(df["kepid"].nunique()),
        "n_features": int(len(kept_features)),
        "n_columns_dropped": int(len(audit_df)),
        "class_mapping": DISPOSITION_MAP,
        "class_counts": {row["disposition_label"]: int(row["count"]) for _, row in class_df.iterrows()},
        "feature_names": kept_features,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Phase 1 complete: %d rows, %d features, %d dropped columns.", len(df), len(kept_features), len(audit_df))
    return summary
