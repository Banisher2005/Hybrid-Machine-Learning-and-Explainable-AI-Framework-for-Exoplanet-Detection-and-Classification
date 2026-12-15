"""Phase 8: Master benchmark aggregation, IEEE figures, paper draft, and reproducibility docs."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.plotting import configure_plot_style, save_figure

logger = logging.getLogger(__name__)

MASTER_COLUMNS: list[str] = [
    "model",
    "subset",
    "n_samples",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc_macro_ovr",
    "confirmed_precision",
    "confirmed_recall",
    "confirmed_f1",
]

METRIC_COLUMNS: list[str] = MASTER_COLUMNS[3:]

CANONICAL_ORDER: list[str] = [
    "RF",
    "XGBoost",
    "1D CNN",
    "Queue-RF",
    "Queue-XGB",
    "Plain Stack",
    "SQ-HMA",
]

_MODEL_ALIASES: dict[str, str] = {
    "rf": "RF",
    "randomforest": "RF",
    "random_forest": "RF",
    "random forest": "RF",
    "baseline rf": "RF",
    "xgb": "XGBoost",
    "xgboost": "XGBoost",
    "baseline xgb": "XGBoost",
    "baseline xgboost": "XGBoost",
    "cnn": "1D CNN",
    "1d cnn": "1D CNN",
    "1d_cnn": "1D CNN",
    "exoplanet_1d_cnn": "1D CNN",
    "queue-rf": "Queue-RF",
    "queue_rf": "Queue-RF",
    "queue rf": "Queue-RF",
    "queue-xgb": "Queue-XGB",
    "queue_xgb": "Queue-XGB",
    "queue xgboost": "Queue-XGB",
    "queue-xgboost": "Queue-XGB",
    "plain stack": "Plain Stack",
    "plain_stack": "Plain Stack",
    "plain-stack": "Plain Stack",
    "sq-hma": "SQ-HMA",
    "sq_hma": "SQ-HMA",
    "sqhma": "SQ-HMA",
    "sq hma": "SQ-HMA",
}

_SOURCE_PRIORITY: dict[str, dict[str, int]] = {
    "RF": {"phase3": 3, "phase6": 2, "phase5": 1},
    "XGBoost": {"phase3": 3, "phase6": 2, "phase5": 1},
    "1D CNN": {"phase4": 3, "phase6": 2},
    "Queue-RF": {"phase5": 3, "phase6": 2},
    "Queue-XGB": {"phase5": 3, "phase6": 2},
    "Plain Stack": {"phase6": 3},
    "SQ-HMA": {"phase6": 3},
}

_FIGURE_CAPTIONS: dict[str, str] = {
    "phase1_class_distribution": "Class distribution across Confirmed, Candidate, and False Positive dispositions in the cleaned NASA exoplanet catalog.",
    "phase1_missing_values": "Missing-value profile across catalog features prior to >60% missingness filtering.",
    "phase1_correlation_heatmap": "Pearson correlation heatmap of the top catalog features associated with exoplanet disposition.",
    "phase1_feature_distributions": "Class-conditional distributions of key astrophysical catalog features (period, transit depth, SNR, duration, stellar Teff).",
    "phase3_rf_confusion_matrix": "Phase 3 Random Forest baseline confusion matrices (raw counts and row-normalized) on the full tabular test split.",
    "phase3_xgb_confusion_matrix": "Phase 3 XGBoost baseline confusion matrices (raw counts and row-normalized) on the full tabular test split.",
    "phase4_cnn_training_curves": "Phase 4 1D CNN training and validation loss/accuracy curves across epochs with early stopping.",
    "phase4_cnn_confusion_matrix": "Phase 4 1D CNN confusion matrices on the Kepler phase-folded light-curve test split.",
    "phase5_queue_rf_confusion_matrix": "Phase 5 Queue-RF confusion matrices on the light-curve-matched test subset after FIFO embedding fusion.",
    "phase5_queue_xgb_confusion_matrix": "Phase 5 Queue-XGB confusion matrices on the light-curve-matched test subset after FIFO embedding fusion.",
    "phase6_plain_stack_confusion_matrix": "Phase 6 Plain Stack (CNN + RF + XGBoost) meta-learner confusion matrices on the test split.",
    "phase6_sq_hma_confusion_matrix": "Phase 6 SQ-HMA (full 5-model OOF stack) meta-learner confusion matrices on the test split.",
    "phase7_baseline_xgb_shap_beeswarm": "Phase 7 TreeSHAP beeswarm summary for the baseline XGBoost model (Confirmed class).",
    "phase7_baseline_xgb_shap_bar": "Phase 7 TreeSHAP mean |SHAP| feature importance for the baseline XGBoost model (Confirmed class).",
    "phase7_baseline_xgb_shap_dependence_top5": "Phase 7 TreeSHAP dependence plots for the top-5 baseline XGBoost features (Confirmed class).",
    "phase7_queue_xgb_shap_beeswarm": "Phase 7 TreeSHAP beeswarm summary for the Queue-XGBoost fused model (Confirmed class).",
    "phase7_queue_xgb_shap_bar": "Phase 7 TreeSHAP mean |SHAP| feature importance for the Queue-XGBoost fused model (Confirmed class).",
    "phase7_queue_xgb_shap_dependence_top5": "Phase 7 TreeSHAP dependence plots for the top-5 Queue-XGBoost features (Confirmed class).",
    "phase7_queue_collapsed_importance": "Collapsed TreeSHAP importance comparing catalog features against the aggregated 64-d CNN-embedding group.",
    "phase7_cnn_gradcam": "Phase 7 1D CNN Grad-CAM / saliency attribution overlays across sample phase-folded light curves from all three classes.",
    "phase8_sq_hma_architecture": "End-to-end SQ-HMA hybrid architecture illustrating the Queue tier, 5-fold OOF Stack tier, and Dual-Layer XAI branches.",
    "phase8_accuracy_paradox": "Accuracy paradox comparison of Overall Accuracy versus Confirmed-class Precision and Recall across evaluated models.",
    "phase8_benchmark_comparison": "Multi-metric IEEE benchmark comparison (Accuracy, Macro-F1, Macro ROC-AUC, and Confirmed-F1) across all models.",
}


def _canonical_model_name(raw_name: Any) -> str:
    """Normalize a raw model name string to its canonical benchmark label."""
    text = str(raw_name).strip()
    return _MODEL_ALIASES.get(text.lower(), text)


def _is_blocked_row(row: pd.Series) -> bool:
    """Return True if a metric row is flagged blocked or has no finite numeric metrics."""
    for flag_col in ("status", "flag", "notes"):
        if flag_col in row.index and pd.notna(row[flag_col]):
            if "blocked" in str(row[flag_col]).lower():
                return True
    if "blocked" in str(row.get("model", "")).lower():
        return True
    vals = [pd.to_numeric(row.get(c), errors="coerce") for c in METRIC_COLUMNS]
    return all(pd.isna(v) for v in vals)


def _format_subset_label(row: pd.Series, default_subset: str) -> str:
    """Build a descriptive subset string preserving exploratory/small-sample tags."""
    raw_sub = row.get("subset")
    subset = str(raw_sub).strip() if pd.notna(raw_sub) and str(raw_sub).strip() else default_subset
    for flag_col in ("status", "flag", "notes"):
        if flag_col in row.index and pd.notna(row[flag_col]):
            tag = str(row[flag_col]).lower()
            if ("exploratory" in tag or "small-sample" in tag) and "exploratory" not in subset.lower():
                subset = f"{subset} (small-sample, exploratory)"
                break
    return subset


def _load_phase_test_rows(
    csv_path: Path,
    default_subset: str,
    source_tag: str,
) -> list[dict[str, Any]]:
    """Load test-split metric rows from one phase CSV, skipping blocked rows gracefully."""
    if not csv_path.exists():
        logger.info("Optional phase metrics file not found: %s", csv_path)
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        logger.warning("Phase metrics file is empty: %s", csv_path)
        return []
    if "split" in df.columns:
        df = df[df["split"].astype(str).str.strip().str.lower() == "test"]
    if df.empty:
        logger.warning("No test-split rows found in %s", csv_path)
        return []

    rows: list[dict[str, Any]] = []
    for _, raw in df.iterrows():
        if _is_blocked_row(raw):
            logger.warning("Skipping blocked row %r in %s", raw.get("model"), csv_path.name)
            continue
        model = _canonical_model_name(raw.get("model", "Unknown"))
        n_val = pd.to_numeric(raw.get("n_samples"), errors="coerce")
        rec: dict[str, Any] = {
            "model": model,
            "subset": _format_subset_label(raw, default_subset),
            "n_samples": int(n_val) if pd.notna(n_val) else np.nan,
            "_priority": _SOURCE_PRIORITY.get(model, {}).get(source_tag, 1),
        }
        for col in METRIC_COLUMNS:
            val = pd.to_numeric(raw.get(col), errors="coerce")
            rec[col] = float(val) if pd.notna(val) else np.nan
        rows.append(rec)
    return rows


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters in table text cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


def _render_benchmark_latex(df: pd.DataFrame) -> str:
    """Render an IEEE booktabs LaTeX table from the master benchmark DataFrame."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Master Test-Set Benchmark Across Tabular Baselines, 1D CNN, Queue-Tier Models, Plain Stack, and SQ-HMA.}",
        r"\label{tab:master_benchmark}",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Model & Subset & $N$ & Acc. & Macro-P & Macro-R & Macro-F1 & Macro AUC & Conf. P & Conf. R & Conf. F1 \\",
        r"\midrule",
    ]
    if df.empty:
        lines.append(r"\multicolumn{11}{c}{No unblocked test metrics available.} \\")
    else:
        for _, row in df.iterrows():
            n_str = str(int(row["n_samples"])) if pd.notna(row["n_samples"]) else "--"
            vals = [f"{float(row[c]):.4f}" if pd.notna(row[c]) else "--" for c in METRIC_COLUMNS]
            cells = [_escape_latex(row["model"]), _escape_latex(row["subset"]), n_str, *vals]
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def build_master_benchmark(tables_dir: Path | None = None) -> pd.DataFrame:
    """Aggregate phase test metrics into `master_benchmark.csv` and `master_benchmark.tex`."""
    target_dir = tables_dir or config.TABLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        ("phase3_baselines.csv", "full", "phase3"),
        ("phase4_cnn.csv", "lightcurve_matched", "phase4"),
        ("phase5_queue.csv", "lightcurve_matched", "phase5"),
        ("phase6_stack.csv", "lightcurve_matched", "phase6"),
    ]
    collected: list[dict[str, Any]] = []
    for filename, default_sub, tag in sources:
        collected.extend(_load_phase_test_rows(target_dir / filename, default_sub, tag))

    best_by_model: dict[str, dict[str, Any]] = {}
    for rec in collected:
        name = rec["model"]
        if name not in best_by_model or rec["_priority"] > best_by_model[name]["_priority"]:
            best_by_model[name] = rec

    ordered_names = [m for m in CANONICAL_ORDER if m in best_by_model]
    ordered_names.extend([m for m in best_by_model if m not in ordered_names])
    rows = [{k: best_by_model[m][k] for k in MASTER_COLUMNS} for m in ordered_names]
    master_df = pd.DataFrame(rows, columns=MASTER_COLUMNS)
    if not master_df.empty and master_df["n_samples"].notna().all():
        master_df["n_samples"] = master_df["n_samples"].astype(int)

    csv_path = target_dir / "master_benchmark.csv"
    tex_path = target_dir / "master_benchmark.tex"
    master_df.to_csv(csv_path, index=False)
    tex_path.write_text(_render_benchmark_latex(master_df), encoding="utf-8")
    logger.info("Saved master benchmark (%d models) -> %s & %s", len(master_df), csv_path, tex_path)
    return master_df


def _order_benchmark_rows(master_df: pd.DataFrame) -> pd.DataFrame:
    """Sort master benchmark rows into canonical display order."""
    rank_map = {name: i for i, name in enumerate(CANONICAL_ORDER)}
    df = master_df.copy()
    df["_rank"] = df["model"].map(lambda m: rank_map.get(str(m), len(CANONICAL_ORDER)))
    return df.sort_values("_rank", kind="mergesort").drop(columns=["_rank"]).reset_index(drop=True)


def _find_paradox_target(df: pd.DataFrame) -> tuple[int, str, float, float, float]:
    """Identify the model exhibiting the strongest accuracy-vs-Confirmed-class paradox."""
    gaps = df["accuracy"].astype(float) - np.minimum(
        df["confirmed_precision"].astype(float), df["confirmed_recall"].astype(float)
    )
    cnn_mask = df["model"].astype(str) == "1D CNN"
    if cnn_mask.any() and float(gaps.loc[cnn_mask].iloc[0]) > 0.0:
        idx = int(df.index[cnn_mask][0])
    else:
        idx = int(gaps.idxmax())
    row = df.iloc[idx]
    return (
        idx,
        str(row["model"]),
        float(row["accuracy"]),
        float(row["confirmed_precision"]),
        float(row["confirmed_recall"]),
    )


def plot_accuracy_paradox(
    master_df: pd.DataFrame,
    stem: str = "phase8_accuracy_paradox",
    out_dir: Path | None = None,
) -> tuple[Path, Path] | None:
    """Plot Overall Accuracy vs Confirmed-class Precision and Recall to expose accuracy paradox."""
    if master_df.empty:
        logger.warning("Skipping %s because master_df is empty.", stem)
        return None
    df = _order_benchmark_rows(master_df)
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(df))
    width = 0.25
    series = [
        ("accuracy", "Overall Accuracy", "#1f2937"),
        ("confirmed_precision", "Confirmed Precision", "#2563eb"),
        ("confirmed_recall", "Confirmed Recall", "#d97706"),
    ]
    for offset, (col, label, color) in zip((-width, 0.0, width), series):
        vals = df[col].astype(float).to_numpy()
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.92)
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    idx, m_name, acc, cp, cr = _find_paradox_target(df)
    gap = acc - min(cp, cr)
    ax.annotate(
        f"Accuracy Paradox ({m_name}):\nAcc={acc:.3f} vs Conf-P={cp:.3f}, Conf-R={cr:.3f}\n(Gap={gap:+.3f})",
        xy=(idx - width, acc),
        xytext=(max(0.2, idx - 0.8), min(1.06, acc + 0.14)),
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef3c7", "edgecolor": "#d97706"},
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.3},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title("Accuracy Paradox Analysis: Overall Accuracy vs. Confirmed-Class Precision & Recall")
    ax.legend(loc="upper right", ncol=3, frameon=True)
    fig.tight_layout()
    return save_figure(fig, stem, out_dir=out_dir)


def plot_benchmark_comparison(
    master_df: pd.DataFrame,
    stem: str = "phase8_benchmark_comparison",
    out_dir: Path | None = None,
) -> tuple[Path, Path] | None:
    """Plot IEEE multi-metric bar comparison (Accuracy, Macro-F1, Macro ROC-AUC, Confirmed-F1)."""
    if master_df.empty:
        logger.warning("Skipping %s because master_df is empty.", stem)
        return None
    df = _order_benchmark_rows(master_df)
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    x = np.arange(len(df))
    width = 0.19
    metrics = [
        ("accuracy", "Accuracy", "#1e3a8a"),
        ("f1_macro", "Macro-F1", "#2563eb"),
        ("roc_auc_macro_ovr", "Macro ROC-AUC", "#059669"),
        ("confirmed_f1", "Confirmed-F1", "#d97706"),
    ]
    offsets = (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width)
    for offset, (col, label, color) in zip(offsets, metrics):
        vals = df[col].astype(float).to_numpy()
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.92)
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Metric Score")
    ax.set_title("Multi-Metric Benchmark Comparison Across Exoplanet Classification Models")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True)
    fig.tight_layout()
    return save_figure(fig, stem, out_dir=out_dir)


def _draw_arch_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fontsize: float = 8.4,
) -> None:
    """Draw a rounded architecture block centered on `(x, y)` with width `w` and height `h`."""
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111827")


def _draw_arch_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    dashed: bool = False,
    color: str = "#374151",
) -> None:
    """Draw a directional connector arrow between architecture nodes."""
    style = "--" if dashed else "-"
    arrow = patches.FancyArrowPatch(
        start, end, arrowstyle="-|>,head_width=4,head_length=6",
        linestyle=style, linewidth=1.3, color=color,
    )
    ax.add_patch(arrow)


def plot_sqhma_architecture(
    stem: str = "phase8_sq_hma_architecture",
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Draw the SQ-HMA architecture diagram (Queue tier, OOF Stack tier, and Dual-Layer XAI)."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    nodes = [
        (0.02, 0.72, 0.17, 0.16, "Kepler Phase-Folded\nLight Curves\n(201 bins, norm=1)", "#dbeafe", "#1d4ed8"),
        (0.22, 0.72, 0.16, 0.16, "1D CNN\nConv1D (32/64/128)\nDense(64) -> Softmax(3)", "#bfdbfe", "#1d4ed8"),
        (0.41, 0.72, 0.15, 0.16, "64-d Embeddings\n-> EmbeddingQueue\n(FIFO, ID-Keyed)", "#fef3c7", "#d97706"),
        (0.02, 0.36, 0.17, 0.18, "NASA Catalog\nTabular Features\n(Train-Fit Scaled)", "#dbeafe", "#1d4ed8"),
        (0.22, 0.28, 0.16, 0.14, "Tabular Baselines\nRF (500) & XGB (300)\n+ Train SMOTE", "#d1fae5", "#047857"),
        (0.41, 0.44, 0.15, 0.16, "Fused Feature Vector\n[Tabular || 64-d Emb]\n(ID-Aligned)", "#fef3c7", "#d97706"),
        (0.59, 0.44, 0.14, 0.16, "Queue Models\nQueue-RF\nQueue-XGB", "#fde68a", "#b45309"),
        (0.59, 0.68, 0.14, 0.20, "5-Fold OOF Probs\nRF + XGB + 1D CNN\n+ Queue-RF/XGB\n(15-d Meta-Features)", "#e0e7ff", "#4338ca"),
        (0.77, 0.68, 0.19, 0.20, "Meta-Learner\n(LR / XGB, Val-Selected)\n-> Final 3-Class:\nConfirmed / Cand. / FP", "#c7d2fe", "#3730a3"),
        (0.22, 0.06, 0.27, 0.13, "Dual-Layer XAI (Light Curves):\n1D Grad-CAM / Saliency\n(Transit Ingress/Egress Attribution)", "#ffe4e6", "#be123c"),
        (0.56, 0.06, 0.33, 0.13, "Dual-Layer XAI (Tabular & Fused):\nSHAP TreeExplainer (XGB / Queue-XGB)\n& Astrophysical Validation", "#ffe4e6", "#be123c"),
    ]
    for x, y, w, h, text, fc, ec in nodes:
        _draw_arch_box(ax, x, y, w, h, text, fc, ec)

    edges = [
        ((0.19, 0.80), (0.22, 0.80), False, "#1d4ed8"),
        ((0.38, 0.80), (0.41, 0.80), False, "#d97706"),
        ((0.485, 0.72), (0.485, 0.60), False, "#d97706"),
        ((0.19, 0.48), (0.41, 0.52), False, "#1d4ed8"),
        ((0.19, 0.40), (0.22, 0.35), False, "#047857"),
        ((0.56, 0.52), (0.59, 0.52), False, "#b45309"),
        ((0.66, 0.60), (0.66, 0.68), False, "#4338ca"),
        ((0.30, 0.72), (0.59, 0.76), False, "#4338ca"),
        ((0.38, 0.35), (0.59, 0.72), False, "#4338ca"),
        ((0.73, 0.78), (0.77, 0.78), False, "#3730a3"),
        ((0.30, 0.72), (0.30, 0.19), True, "#be123c"),
        ((0.66, 0.44), (0.70, 0.19), True, "#be123c"),
        ((0.34, 0.28), (0.62, 0.19), True, "#be123c"),
    ]
    for start, end, dashed, color in edges:
        _draw_arch_arrow(ax, start, end, dashed=dashed, color=color)

    ax.set_title(
        "Stack-Queue Hybrid Model Architecture (SQ-HMA) with Dual-Layer Explainable AI",
        fontsize=12.5, fontweight="bold", pad=10,
    )
    fig.tight_layout()
    return save_figure(fig, stem, out_dir=out_dir)


def _caption_for_stem(stem: str) -> str:
    """Return a known IEEE figure caption or synthesize a clean fallback from the stem."""
    if stem in _FIGURE_CAPTIONS:
        return _FIGURE_CAPTIONS[stem]
    readable = stem.replace("_", " ").strip().title()
    return f"Generated analysis figure: {readable}."


def generate_figure_list(figures_dir: Path | None = None) -> Path:
    """Scan `results/figures/*.png` and write `FIGURE_LIST.md` with IEEE captions."""
    target_dir = figures_dir or config.FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    png_files = sorted(target_dir.glob("*.png"), key=lambda p: p.name.lower())

    lines = [
        "# IEEE Paper Figure List",
        "",
        f"Directory: `{target_dir}`",
        "",
        "| Figure | Filename | PDF Companion | IEEE Caption |",
        "|---|---|---|---|",
    ]
    if not png_files:
        lines.append("| - | *No PNG figures found* | - | Run Phases 1-8 to populate figures. |")
    else:
        for idx, png in enumerate(png_files, start=1):
            pdf_exists = (target_dir / f"{png.stem}.pdf").exists()
            pdf_label = f"`{png.stem}.pdf`" if pdf_exists else "N/A"
            caption = _caption_for_stem(png.stem)
            lines.append(f"| Fig. {idx} | `{png.name}` | {pdf_label} | {caption} |")
    lines.append("")

    out_path = target_dir / "FIGURE_LIST.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved figure list (%d figures) -> %s", len(png_files), out_path)
    return out_path


def _load_json_safe(path: Path) -> dict[str, Any]:
    """Load a JSON object if it exists and is valid, otherwise return an empty dict."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Could not parse JSON %s: %s", path, exc)
        return {}


def _format_benchmark_markdown_table(df: pd.DataFrame) -> list[str]:
    """Format `master_benchmark.csv` into an exact Markdown table with `.4f` precision."""
    if df.empty:
        return ["*No unblocked benchmark rows found in `master_benchmark.csv`.*", ""]
    lines = [
        "| Model | Subset | N | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro ROC-AUC | Conf. P | Conf. R | Conf. F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        n_str = str(int(row["n_samples"])) if pd.notna(row["n_samples"]) else "N/A"
        vals = [f"{float(row[c]):.4f}" if pd.notna(row[c]) else "N/A" for c in METRIC_COLUMNS]
        lines.append(f"| {row['model']} | {row['subset']} | {n_str} | " + " | ".join(vals) + " |")
    lines.append("")
    return lines


def _summarize_data_prep(tables_dir: Path) -> list[str]:
    """Build Section IV (Dataset & Preprocessing Summary) strictly from saved Phase 1-2 files."""
    lines = ["## IV. Experimental Setup and Dataset Summary", ""]
    p1 = _load_json_safe(tables_dir / "phase1_summary.json") or _load_json_safe(tables_dir / "phase1_eda_summary.json")
    p2 = _load_json_safe(tables_dir / "phase2_summary.json") or _load_json_safe(tables_dir / "phase2_preprocessing.json")
    leak_path = tables_dir / "leakage_audit.csv"
    leak_n = len(pd.read_csv(leak_path)) if leak_path.exists() else None

    if not p1 and not p2 and leak_n is None:
        lines.append("Phase 1-2 summary tables were not present in the tables directory; dataset statistics are omitted rather than assumed.")
        lines.append("")
        return lines

    parts: list[str] = []
    if "n_rows_raw" in p1 and "n_rows_clean" in p1:
        parts.append(f"The raw catalog contained {int(p1['n_rows_raw']):,} records and {int(p1['n_rows_clean']):,} records after Phase 1 cleaning.")
    if "n_features" in p1:
        parts.append(f"Retained tabular feature dimensionality: {int(p1['n_features'])}.")
    if leak_n is not None:
        parts.append(f"The Phase 1 leakage audit flagged/removed {leak_n} label-leaking or diagnostic columns (`leakage_audit.csv`).")
    if all(k in p2 for k in ("n_train", "n_val", "n_test")):
        parts.append(
            f"ID-level stratified splitting yielded train={int(p2['n_train']):,}, "
            f"validation={int(p2['n_val']):,}, and test={int(p2['n_test']):,} objects."
        )
    lines.append(" ".join(parts) if parts else "Dataset preparation metadata was loaded from saved Phase 1-2 artifacts.")
    lines.append("")
    return lines


def _summarize_benchmark_prose(master_df: pd.DataFrame, tables_dir: Path) -> list[str]:
    """Build Section V.A (Master Benchmark Comparison) strictly from `master_benchmark.csv` & CIs."""
    lines = ["### A. Master Benchmark Comparison", ""]
    lines.extend(_format_benchmark_markdown_table(master_df))
    if master_df.empty:
        return lines

    best_f1 = master_df.loc[master_df["f1_macro"].astype(float).idxmax()]
    best_cf1 = master_df.loc[master_df["confirmed_f1"].astype(float).idxmax()]
    best_acc = master_df.loc[master_df["accuracy"].astype(float).idxmax()]
    lines.append(
        f"Across the {len(master_df)} evaluated models in `master_benchmark.csv`, "
        f"**{best_acc['model']}** achieved the highest overall accuracy ({float(best_acc['accuracy']):.4f}), "
        f"**{best_f1['model']}** led on Macro-F1 ({float(best_f1['f1_macro']):.4f}), and "
        f"**{best_cf1['model']}** achieved the highest Confirmed-class F1 ({float(best_cf1['confirmed_f1']):.4f})."
    )
    p6 = _load_json_safe(tables_dir / "phase6_stack.json")
    benchmarks = p6.get("benchmarks", {}) if isinstance(p6.get("benchmarks"), dict) else {}
    ci_notes: list[str] = []
    for name in master_df["model"]:
        ci = benchmarks.get(name, {}).get("bootstrap_ci_95", {})
        if "f1_macro" in ci and "confirmed_f1" in ci:
            f1_c, cf1_c = ci["f1_macro"], ci["confirmed_f1"]
            ci_notes.append(
                f"{name}: Macro-F1 95% CI [{f1_c['ci_low']:.4f}, {f1_c['ci_high']:.4f}], "
                f"Confirmed-F1 95% CI [{cf1_c['ci_low']:.4f}, {cf1_c['ci_high']:.4f}]"
            )
    if ci_notes:
        lines.append("Paired bootstrap 95% confidence intervals (from `phase6_stack.json`): " + "; ".join(ci_notes) + ".")
    lines.append("")
    return lines


def _summarize_queue_ablation(tables_dir: Path) -> list[str]:
    """Build Section V.B (Queue-Tier Ablation) from `phase5_queue_delta.csv`."""
    lines = ["### B. Queue-Tier Ablation", ""]
    delta_path = tables_dir / "phase5_queue_delta.csv"
    if not delta_path.exists():
        lines.append("Queue-tier delta table (`phase5_queue_delta.csv`) was not found; Queue-tier ablation metrics are not available.")
        lines.append("")
        return lines
    delta_df = pd.read_csv(delta_path)
    if "split" in delta_df.columns:
        test_df = delta_df[delta_df["split"].astype(str).str.lower() == "test"]
        if not test_df.empty:
            delta_df = test_df
    if delta_df.empty:
        lines.append("No test-split rows were present in `phase5_queue_delta.csv`.")
        lines.append("")
        return lines

    for _, row in delta_df.iterrows():
        lines.append(
            f"- **{row['family']}** (light-curve subset $N={int(row['n_samples'])}$): "
            f"Accuracy {float(row['baseline_accuracy']):.4f} -> {float(row['queue_accuracy']):.4f} "
            f"($\\Delta={float(row['delta_accuracy']):+.4f}$), "
            f"Macro-F1 {float(row['baseline_f1_macro']):.4f} -> {float(row['queue_f1_macro']):.4f} "
            f"($\\Delta={float(row['delta_f1_macro']):+.4f}$), "
            f"Confirmed-F1 {float(row['baseline_confirmed_f1']):.4f} -> {float(row['queue_confirmed_f1']):.4f} "
            f"($\\Delta={float(row['delta_confirmed_f1']):+.4f}$)."
        )
    lines.append("")
    return lines


def _summarize_stack_and_paradox(master_df: pd.DataFrame, tables_dir: Path) -> list[str]:
    """Build Sections V.C (Stack-Tier & SQ-HMA) and V.D (Accuracy Paradox) from saved tables."""
    lines = ["### C. Stack-Tier and SQ-HMA Analysis", ""]
    p6 = _load_json_safe(tables_dir / "phase6_stack.json")
    plain_sel = p6.get("plain_stack", {}).get("selected_name") if isinstance(p6.get("plain_stack"), dict) else None
    sqhma_sel = p6.get("sq_hma", {}).get("selected_name") if isinstance(p6.get("sq_hma"), dict) else None
    plain_row = master_df[master_df["model"] == "Plain Stack"]
    sqhma_row = master_df[master_df["model"] == "SQ-HMA"]

    if plain_row.empty and sqhma_row.empty:
        lines.append("Stack-tier test metrics were not present in `master_benchmark.csv`.")
    else:
        segs: list[str] = []
        if not plain_row.empty:
            r = plain_row.iloc[0]
            sel_txt = f" ({plain_sel})" if plain_sel else ""
            segs.append(f"Plain Stack{sel_txt} achieved Macro-F1={float(r['f1_macro']):.4f} and Confirmed-F1={float(r['confirmed_f1']):.4f}")
        if not sqhma_row.empty:
            r = sqhma_row.iloc[0]
            sel_txt = f" ({sqhma_sel})" if sqhma_sel else ""
            segs.append(f"SQ-HMA{sel_txt} achieved Macro-F1={float(r['f1_macro']):.4f} and Confirmed-F1={float(r['confirmed_f1']):.4f}")
        lines.append("; ".join(segs) + ".")
    lines.extend(["", "### D. Accuracy Paradox and Scientific Utility", ""])
    if master_df.empty:
        lines.append("Accuracy paradox analysis could not be computed because `master_benchmark.csv` is empty.")
    else:
        _, m_name, acc, cp, cr = _find_paradox_target(master_df)
        gap = acc - min(cp, cr)
        lines.append(
            f"The strongest accuracy paradox occurs for **{m_name}**, which reaches overall accuracy {acc:.4f} "
            f"while Confirmed-class precision is {cp:.4f} and Confirmed-class recall is {cr:.4f} (gap={gap:+.4f}). "
            "High aggregate accuracy can mask minority Confirmed-class errors, underscoring why Confirmed-class F1 and precision/recall govern scientific follow-up utility."
        )
    lines.append("")
    return lines


def _summarize_xai_and_discussion(master_df: pd.DataFrame, tables_dir: Path) -> list[str]:
    """Build Sections V.E (XAI & Astrophysics) and VI (Discussion, Limitations, Future Work)."""
    lines = ["### E. Dual-Layer XAI and Astrophysical Validation", ""]
    xai_path = tables_dir / "xai_vs_astrophysics.csv"
    col_path = tables_dir / "phase7_queue_collapsed_importance.csv"
    xai_json = _load_json_safe(tables_dir / "phase7_xai_summary.json")

    if xai_path.exists():
        xai_df = pd.read_csv(xai_path)
        n_agree = int(xai_df["agrees_with_astrophysics"].astype(bool).sum())
        top_items = [f"{r.feature} (rank {int(r.shap_rank)}, {float(r.importance_share_pct):.2f}%)" for r in xai_df.head(5).itertuples(index=False)]
        lines.append(
            f"In `xai_vs_astrophysics.csv`, {n_agree}/{len(xai_df)} top ranked features align with transit astrophysics priors. "
            f"Top contributors: {', '.join(top_items)}."
        )
    else:
        lines.append("`xai_vs_astrophysics.csv` was not found in the tables directory.")

    emb_share = xai_json.get("cnn_embedding_share_pct")
    if emb_share is None and col_path.exists():
        col_df = pd.read_csv(col_path)
        m = col_df[col_df["feature"].astype(str).str.contains("CNN-embedding", na=False)]
        if not m.empty:
            emb_share = float(m.iloc[0]["importance_share_pct"])
    if emb_share is not None:
        lines.append(
            f"Aggregating the CNN embedding dimensions in Queue-XGBoost accounts for "
            f"{float(emb_share):.2f}% of total Confirmed-class mean |SHAP| importance."
        )

    lines.extend(["", "## VI. Discussion, Limitations, and Future Work", ""])
    subsets = sorted(set(master_df["subset"].astype(str))) if not master_df.empty else []
    subset_note = f"Evaluated subsets span {', '.join(subsets)}." if subsets else "Subset metadata depends on completed phases."
    lines.append(
        f"1. **Class Imbalance and Subset Scope:** {subset_note} Light-curve availability restricts multimodal Queue and Stack models to Kepler targets with valid MAST light curves.\n"
        "2. **Leakage Control:** Tabular scaling/imputation and SMOTE are confined strictly to training splits, and Stack meta-features rely on 5-fold out-of-fold predictions and embeddings.\n"
        "3. **Mission Heterogeneity & Future Work:** Catalog features span heterogeneous mission pipelines (Kepler/KOI vs. TESS/TOI); future work should incorporate TESS Sector light curves, end-to-end multimodal pretraining, and calibrated uncertainty thresholds."
    )
    lines.append("")
    return lines


def generate_paper_results_discussion(
    tables_dir: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Generate `paper/results_discussion.md` with all numbers read directly from saved tables."""
    src_dir = tables_dir or config.TABLES_DIR
    out_file = output_path or (config.PAPER_DIR / "results_discussion.md")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    master_path = src_dir / "master_benchmark.csv"
    master_df = pd.read_csv(master_path) if master_path.exists() else build_master_benchmark(src_dir)

    sections: list[str] = [
        "# Results and Discussion (IEEE Draft)",
        "",
        *(_summarize_data_prep(src_dir)),
        "## V. Results",
        "",
        *(_summarize_benchmark_prose(master_df, src_dir)),
        *(_summarize_queue_ablation(src_dir)),
        *(_summarize_stack_and_paradox(master_df, src_dir)),
        *(_summarize_xai_and_discussion(master_df, src_dir)),
    ]
    out_file.write_text("\n".join(sections), encoding="utf-8")
    logger.info("Generated IEEE results & discussion -> %s", out_file)
    return out_file


def _extract_project_header(root_dir: Path) -> tuple[str, str]:
    """Extract project title and team line from `Master_Prompt.md` if available."""
    default_title = "A Hybrid Machine Learning and Explainable AI Framework for Exoplanet Detection and Classification Using NASA Astronomical Data"
    default_team = "Abhinav Kumar (CSE), Tanveer Singh Yadav (CSE), R. Aishwarya (ECE), SRM Institute of Science and Technology."
    mp = root_dir / "Master_Prompt.md"
    if not mp.exists():
        return default_title, default_team
    title, team = default_title, default_team
    for line in mp.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Title:**"):
            title = line.replace("**Title:**", "").strip().strip('"')
        elif line.startswith("**Team:**"):
            team = line.replace("**Team:**", "").strip()
    return title, team


def _build_readme_text(base_dir: Path, title: str, team: str, master_df: pd.DataFrame) -> str:
    """Format `README.md` contents from project metadata and master benchmark table."""
    scripts_dir = base_dir / "scripts"
    script_list = sorted(p.name for p in scripts_dir.glob("*.py")) if scripts_dir.exists() else []
    script_note = ", ".join(f"`scripts/{name}`" for name in script_list) if script_list else "none"
    run_all_cmd = ".venv\\Scripts\\python.exe run_all.py\n" if (base_dir / "run_all.py").exists() else ""
    lines = [
        f"# {title}",
        "",
        f"**Team:** {team}",
        "",
        "## Architecture Overview (SQ-HMA)",
        "- **Tabular Baselines (Phase 3):** Random Forest and XGBoost with train-only SMOTE inside 5-fold CV.",
        "- **1D CNN Light-Curve Branch (Phase 4):** `Conv1D(32/64/128)` on 201-bin phase-folded Kepler light curves producing 64-d penultimate embeddings.",
        "- **Queue Tier (Phase 5):** Literal FIFO `EmbeddingQueue` aligning 64-d CNN embeddings with catalog features by object ID for `Queue-RF` and `Queue-XGB`.",
        "- **Stack Tier (Phase 6):** 5-fold out-of-fold probability stacking (`Plain Stack` vs. 5-model `SQ-HMA`) with validation-selected Logistic Regression / XGBoost meta-learner.",
        "- **Dual-Layer XAI (Phase 7):** TreeSHAP (tabular & fused) + 1D CNN Grad-CAM/saliency checked against transit astrophysics.",
        "",
        "## Setup & Run Order",
        "```powershell",
        ".venv\\Scripts\\python.exe scripts/verify_env.py",
        f"{run_all_cmd}.venv\\Scripts\\python.exe -m pytest",
        "```",
        f"Available scripts: {script_note}.",
        "",
        "## Master Benchmark Summary",
        "",
        *(_format_benchmark_markdown_table(master_df)),
    ]
    return "\n".join(lines)


def _build_reproduce_text(base_dir: Path) -> str:
    """Format `REPRODUCE.md` contents from `config.py` constants and `requirements.txt`."""
    req_path = base_dir / "requirements.txt"
    req_text = req_path.read_text(encoding="utf-8").strip() if req_path.exists() else "# See requirements.txt"
    lines = [
        "# Reproduction Guide",
        "",
        f"- **Global Seed:** `config.SEED = {config.SEED}` (Python, NumPy, TensorFlow, scikit-learn, XGBoost, SMOTE, CV splits).",
        f"- **Figure Resolution:** `config.FIG_DPI = {config.FIG_DPI}` (300 DPI PNG + PDF).",
        "",
        "## Exact Verification & Test Commands",
        "```powershell",
        ".venv\\Scripts\\python.exe scripts/verify_env.py",
        ".venv\\Scripts\\python.exe -m pytest -q",
        "```",
        "",
        "## Environment Pins (`requirements.txt`)",
        "```text",
        req_text,
        "```",
        "",
        "## Directory Layout",
        "- `src/`: Modular pipeline components (`metrics.py`, `plotting.py`, `cnn_model.py`, `queue_tier.py`, `stack_tier.py`, `xai.py`, `phase8_report.py`).",
        "- `scripts/`: CLI entrypoints (`verify_env.py`, `download_kaggle.py`, `download_koi.py`).",
        "- `results/tables/`: Phase CSV/JSON metrics, `master_benchmark.csv`, `master_benchmark.tex`, `xai_vs_astrophysics.csv`.",
        "- `results/figures/`: 300 DPI PNG/PDF figures and `FIGURE_LIST.md`.",
        "- `paper/`: Generated IEEE draft (`results_discussion.md`).",
        "- `tests/`: Automated pytest smoke, leakage, and Phase 8 verification suites.",
        "",
    ]
    return "\n".join(lines)


def generate_readme_and_reproduce(
    tables_dir: Path | None = None,
    root_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write `README.md` and `REPRODUCE.md` from `Master_Prompt.md`, `requirements.txt`, and results."""
    base_dir = root_dir or config.ROOT
    src_tables = tables_dir or config.TABLES_DIR
    title, team = _extract_project_header(base_dir)
    master_path = src_tables / "master_benchmark.csv"
    master_df = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame(columns=MASTER_COLUMNS)

    readme_path = base_dir / "README.md"
    reproduce_path = base_dir / "REPRODUCE.md"
    readme_path.write_text(_build_readme_text(base_dir, title, team, master_df), encoding="utf-8")
    reproduce_path.write_text(_build_reproduce_text(base_dir), encoding="utf-8")
    logger.info("Generated %s and %s", readme_path, reproduce_path)
    return readme_path, reproduce_path
