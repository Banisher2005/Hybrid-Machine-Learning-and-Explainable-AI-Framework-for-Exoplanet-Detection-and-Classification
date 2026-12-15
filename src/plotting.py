"""Shared Matplotlib/Seaborn figure helpers (300 DPI PNG + PDF)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config

logger = logging.getLogger(__name__)


def configure_plot_style() -> None:
    """Apply clean publication-ready styling."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update({
        "figure.dpi": config.FIG_DPI,
        "savefig.dpi": config.FIG_DPI,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })


def save_figure(fig: plt.Figure, stem: str, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Save a Matplotlib figure as both 300 DPI PNG and PDF, then close it."""
    target_dir = out_dir or config.FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / f"{stem}.png"
    pdf_path = target_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=config.FIG_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure %s (.png & .pdf)", stem)
    return png_path, pdf_path


def plot_confusion_matrices(
    cm: np.ndarray,
    cm_norm: np.ndarray,
    class_names: list[str],
    title: str,
    stem: str,
) -> tuple[Path, Path]:
    """Plot raw-count and row-normalized confusion matrices side by side."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=axes[0], cbar=False,
    )
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0,
        xticklabels=class_names, yticklabels=class_names, ax=axes[1], cbar=True,
    )
    axes[1].set_title(f"{title} (Row-Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    fig.tight_layout()
    return save_figure(fig, stem)
