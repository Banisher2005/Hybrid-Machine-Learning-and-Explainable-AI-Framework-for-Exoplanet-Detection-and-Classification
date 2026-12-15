"""CLI entry point for Phase 5: Queue-tier FIFO fusion and Queue-RF / Queue-XGB."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.metrics import CLASS_NAMES
from src.plotting import plot_confusion_matrices
from src.queue_tier import train_and_eval_queue_models

logger = logging.getLogger(__name__)


def _outputs_ready() -> bool:
    """Return True if all Phase 5 tables, models, and figures exist."""
    required = [
        config.TABLES_DIR / "phase5_queue.csv",
        config.TABLES_DIR / "phase5_queue.json",
        config.TABLES_DIR / "phase5_queue_delta.csv",
        config.MODELS_DIR / "queue_rf.joblib",
        config.MODELS_DIR / "queue_xgb.joblib",
        config.FIGURES_DIR / "phase5_queue_rf_confusion_matrix.png",
        config.FIGURES_DIR / "phase5_queue_xgb_confusion_matrix.png",
    ]
    return all(p.exists() for p in required)


def _tag_exploratory_if_needed() -> None:
    """Propagate Phase 4 small-sample exploratory flag to Phase 5 CSV if applicable."""
    p4_json = config.TABLES_DIR / "phase4_cnn.json"
    p5_csv = config.TABLES_DIR / "phase5_queue.csv"
    if not p4_json.exists() or not p5_csv.exists():
        return
    meta = json.loads(p4_json.read_text(encoding="utf-8"))
    if meta.get("small_sample_exploratory"):
        df = pd.read_csv(p5_csv)
        df["status"] = "small-sample, exploratory"
        df.to_csv(p5_csv, index=False)


def run_phase5(force: bool = False) -> pd.DataFrame:
    """Execute Phase 5 Queue-tier training, delta comparison, and confusion-matrix plots."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    csv_path = config.TABLES_DIR / "phase5_queue.csv"
    if not force and _outputs_ready():
        logger.info("Phase 5 outputs already exist; skipping (use --force to regenerate).")
        return pd.read_csv(csv_path)

    npz = np.load(config.DATA_PROCESSED / "splits_arrays.npz", allow_pickle=False)
    feature_names: list[str] = json.loads(
        (config.PREPROC_DIR / "feature_names.json").read_text(encoding="utf-8")
    )
    emb_df = pd.read_parquet(config.EMBED_DIR / "embeddings.parquet")
    rf_base = joblib.load(config.MODELS_DIR / "rf_baseline.joblib")
    xgb_base = joblib.load(config.MODELS_DIR / "xgb_baseline.joblib")

    result = train_and_eval_queue_models(
        X_train_tab=npz["X_train"],
        y_train=npz["y_train"],
        train_ids=npz["train_kepoi"],
        X_val_tab=npz["X_val"],
        y_val=npz["y_val"],
        val_ids=npz["val_kepoi"],
        X_test_tab=npz["X_test"],
        y_test=npz["y_test"],
        test_ids=npz["test_kepoi"],
        emb_df=emb_df,
        tab_feature_names=feature_names,
        seed=config.SEED,
        id_col="kepoi_name",
        baseline_rf_model=rf_base,
        baseline_xgb_model=xgb_base,
        output_dir=config.TABLES_DIR,
        models_dir=config.MODELS_DIR,
    )
    _tag_exploratory_if_needed()

    for label, stem in (
        ("Queue-RF", "phase5_queue_rf_confusion_matrix"),
        ("Queue-XGB", "phase5_queue_xgb_confusion_matrix"),
    ):
        test_m = result["details"][label]["test"]
        plot_confusion_matrices(
            np.asarray(test_m["confusion_matrix"], dtype=int),
            np.asarray(test_m["confusion_matrix_normalized"], dtype=float),
            CLASS_NAMES,
            title=f"{label} (Test)",
            stem=stem,
        )

    logger.info("Phase 5 complete: matched_counts=%s", result["matched_counts"])
    return pd.read_csv(csv_path)


def main() -> None:
    """Parse CLI arguments and run Phase 5 Queue tier."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 5 Queue-tier feature fusion and models.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they exist.")
    args = parser.parse_args()
    run_phase5(force=args.force)


if __name__ == "__main__":
    main()
