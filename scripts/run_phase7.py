"""CLI entry point for Phase 7: Dual-Layer XAI (TreeSHAP + 1D CNN Grad-CAM/Saliency)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.metrics import CLASS_NAMES
from src.queue_tier import _align_split_with_queue, _resolve_emb_columns
from src.xai import (
    build_xai_vs_astrophysics_table,
    compute_shap_tree_explanations,
    plot_cnn_gradcam_grid,
    plot_shap_suite,
    summarize_queue_embedding_share,
)

logger = logging.getLogger(__name__)


def _outputs_ready() -> bool:
    """Return True if all Phase 7 tables and key figures already exist."""
    required = [
        config.TABLES_DIR / "phase7_xai_summary.json",
        config.TABLES_DIR / "phase7_queue_collapsed_importance.csv",
        config.TABLES_DIR / "xai_vs_astrophysics.csv",
        config.FIGURES_DIR / "phase7_baseline_xgb_shap_beeswarm.png",
        config.FIGURES_DIR / "phase7_queue_xgb_shap_beeswarm.png",
        config.FIGURES_DIR / "phase7_queue_collapsed_importance.png",
        config.FIGURES_DIR / "phase7_cnn_gradcam.png",
    ]
    return all(p.exists() for p in required)


def _run_shap_explanations(
    tab_npz: Any,
    feature_names: list[str],
    emb_df: pd.DataFrame,
    max_shap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, float, int, int]:
    """Run TreeSHAP on baseline XGBoost and Queue-XGB, collapse embeddings, and save CSVs."""
    xgb_base = joblib.load(config.MODELS_DIR / "xgb_baseline.joblib")
    xgb_queue = joblib.load(config.MODELS_DIR / "queue_xgb.joblib")

    shap_base, X_base_sub, imp_base_df = compute_shap_tree_explanations(
        xgb_base, tab_npz["X_test"], feature_names, confirmed_idx=0,
        max_samples=max_shap_samples, seed=config.SEED,
    )
    plot_shap_suite(shap_base, X_base_sub, feature_names, prefix="phase7_baseline_xgb", top_k_dep=5)
    imp_base_df.to_csv(config.TABLES_DIR / "phase7_baseline_shap_importance.csv", index=False)

    emb_id_col, emb_cols = _resolve_emb_columns(emb_df, id_col="kepoi_name")
    _, _, _, X_te_fused, fused_names = _align_split_with_queue(
        tab_npz["X_test"], tab_npz["y_test"], tab_npz["test_kepoi"],
        emb_df, emb_id_col, emb_cols, feature_names, "test",
    )
    shap_queue, X_queue_sub, imp_queue_df = compute_shap_tree_explanations(
        xgb_queue, X_te_fused, fused_names, confirmed_idx=0,
        max_samples=max_shap_samples, seed=config.SEED,
    )
    plot_shap_suite(shap_queue, X_queue_sub, fused_names, prefix="phase7_queue_xgb", top_k_dep=5)
    imp_queue_df.to_csv(config.TABLES_DIR / "phase7_queue_shap_importance.csv", index=False)

    collapsed_df, cnn_emb_share_pct = summarize_queue_embedding_share(
        imp_queue_df, emb_prefix="emb_", stem="phase7_queue_collapsed_importance",
        top_n=15, plot=True,
    )
    collapsed_df.to_csv(config.TABLES_DIR / "phase7_queue_collapsed_importance.csv", index=False)
    return imp_base_df, collapsed_df, cnn_emb_share_pct, len(X_base_sub), len(X_queue_sub)


def run_phase7(force: bool = False, max_shap_samples: int = 1000) -> dict[str, Any]:
    """Execute Phase 7 TreeSHAP, embedding-share analysis, Grad-CAM, and astrophysics check."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    summary_path = config.TABLES_DIR / "phase7_xai_summary.json"
    if not force and _outputs_ready():
        logger.info("Phase 7 outputs already exist; skipping (use --force to regenerate).")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    tab_npz = np.load(config.DATA_PROCESSED / "splits_arrays.npz", allow_pickle=False)
    lc_npz = np.load(config.DATA_PROCESSED / "lightcurve_dataset.npz", allow_pickle=False)
    feature_names: list[str] = json.loads(
        (config.PREPROC_DIR / "feature_names.json").read_text(encoding="utf-8")
    )
    emb_df = pd.read_parquet(config.EMBED_DIR / "embeddings.parquet")
    cnn_model = tf.keras.models.load_model(config.MODELS_DIR / "cnn_lightcurve.keras")

    imp_base_df, collapsed_df, cnn_emb_share_pct, n_base, n_queue = _run_shap_explanations(
        tab_npz, feature_names, emb_df, max_shap_samples
    )

    X_lc_test = np.asarray(lc_npz["X_test"], dtype=np.float32)
    y_lc_test = np.asarray(lc_npz["y_test"], dtype=int)
    y_lc_prob = cnn_model.predict(X_lc_test, batch_size=64, verbose=0)
    gradcam_records = plot_cnn_gradcam_grid(
        cnn_model, X_lc_test, y_lc_test, y_lc_prob, CLASS_NAMES, stem="phase7_cnn_gradcam"
    )
    xai_df = build_xai_vs_astrophysics_table(
        collapsed_df, top_n=15, out_path=config.TABLES_DIR / "xai_vs_astrophysics.csv"
    )
    summary: dict[str, Any] = {
        "cnn_embedding_share_pct": float(cnn_emb_share_pct),
        "cnn_emb_share_pct": float(cnn_emb_share_pct),
        "gradcam_methods": sorted({str(r["method_used"]) for r in gradcam_records}),
        "gradcam_samples": gradcam_records,
        "n_shap_base_samples": n_base,
        "n_shap_queue_samples": n_queue,
        "top_base_features": imp_base_df.head(10)["feature"].tolist(),
        "top_queue_collapsed_features": collapsed_df.head(10)["feature"].tolist(),
        "n_xai_astro_agree": int(xai_df["agrees_with_astrophysics"].astype(bool).sum()),
        "n_xai_astro_total": int(len(xai_df)),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Phase 7 complete: CNN-embedding SHAP share=%.2f%%", cnn_emb_share_pct)
    return summary


def main() -> None:
    """Parse CLI arguments and run Phase 7 Dual-Layer XAI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 7 SHAP and 1D CNN Grad-CAM XAI.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they exist.")
    parser.add_argument("--max-shap-samples", type=int, default=1000, help="Max test rows for TreeSHAP.")
    args = parser.parse_args()
    run_phase7(force=args.force, max_shap_samples=args.max_shap_samples)


if __name__ == "__main__":
    main()
