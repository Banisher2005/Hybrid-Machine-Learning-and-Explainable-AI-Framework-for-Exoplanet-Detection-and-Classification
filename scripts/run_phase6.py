"""CLI entry point for Phase 6: 5-fold OOF Stacking (Plain Stack and SQ-HMA)."""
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

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.metrics import (
    CLASS_NAMES,
    compute_classification_metrics,
    flatten_metrics_row,
    save_metrics_bundle,
)
from src.plotting import plot_confusion_matrices
from src.stack_tier import build_oof_meta_features, evaluate_stack_tier

logger = logging.getLogger(__name__)

_CANONICAL_BENCHMARK_KEYS: dict[str, str] = {
    "CNN": "1D CNN",
    "XGB": "XGBoost",
}


def _outputs_ready() -> bool:
    """Return True if all Phase 6 tables, models, and figures exist."""
    required = [
        config.TABLES_DIR / "phase6_stack.csv",
        config.TABLES_DIR / "phase6_stack.json",
        config.MODELS_DIR / "plain_stack_meta.joblib",
        config.MODELS_DIR / "sq_hma_meta.joblib",
        config.FIGURES_DIR / "phase6_plain_stack_confusion_matrix.png",
        config.FIGURES_DIR / "phase6_sq_hma_confusion_matrix.png",
    ]
    return all(p.exists() for p in required)


def _align_tab_and_lc(
    tab_npz: Any,
    lc_npz: Any,
) -> dict[str, np.ndarray]:
    """Align tabular and light-curve splits strictly by `kepoi_name`."""
    aligned: dict[str, np.ndarray] = {}
    seen_ids: dict[str, set[str]] = {}

    for sp in ("train", "val", "test"):
        tab_ids = [str(k) for k in tab_npz[f"{sp}_kepoi"]]
        tab_lookup = {k: idx for idx, k in enumerate(tab_ids)}
        lc_ids = [str(k) for k in lc_npz[f"{sp}_kepoi"]]

        lc_keep: list[int] = []
        tab_keep: list[int] = []
        kept_names: list[str] = []
        for lc_idx, kname in enumerate(lc_ids):
            if kname in tab_lookup:
                lc_keep.append(lc_idx)
                tab_keep.append(tab_lookup[kname])
                kept_names.append(kname)

        if not kept_names:
            raise ValueError(f"Zero aligned KOIs for split {sp!r}.")

        y_tab_sub = np.asarray(tab_npz[f"y_{sp}"][tab_keep], dtype=int)
        y_lc_sub = np.asarray(lc_npz[f"y_{sp}"][lc_keep], dtype=int)
        if not np.array_equal(y_tab_sub, y_lc_sub):
            raise ValueError(f"Target mismatch between tabular and light-curve arrays on {sp!r}.")

        seen_ids[sp] = set(kept_names)
        aligned[f"X_tab_{sp}"] = np.asarray(tab_npz[f"X_{sp}"][tab_keep], dtype=float)
        aligned[f"X_lc_{sp}"] = np.asarray(lc_npz[f"X_{sp}"][lc_keep], dtype=np.float32)
        aligned[f"y_{sp}"] = y_tab_sub
        logger.info("Aligned %-5s split: %d KOIs", sp, len(kept_names))

    if (seen_ids["train"] & seen_ids["val"]) or (seen_ids["train"] & seen_ids["test"]) or (
        seen_ids["val"] & seen_ids["test"]
    ):
        raise ValueError("KOI ID overlap detected across aligned splits.")
    return aligned


def _serialize_meta_result(res: dict[str, Any]) -> dict[str, Any]:
    """Extract JSON-serializable summary fields from `train_and_select_meta_learner` output."""
    return {
        "selected_name": res["selected_name"],
        "val_metrics_by_candidate": res["val_metrics_by_candidate"],
        "selected_val_metrics": res["selected_val_metrics"],
        "test_metrics": res["test_metrics"],
    }


def _build_phase6_outputs(
    meta_bundle: Any,
    stack_res: dict[str, Any],
    y_val: np.ndarray,
    is_small_sample: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build CSV rows and JSON bundle compatible with `src.phase8_report`."""
    rows: list[dict[str, Any]] = []
    for name, val_prob in meta_bundle.val_probs.items():
        m_val = compute_classification_metrics(y_val, val_prob)
        rows.append(flatten_metrics_row(name, "val", m_val, subset_desc="lightcurve_matched"))

    for key, label in (("plain_stack", "Plain Stack"), ("sq_hma", "SQ-HMA")):
        rows.append(
            flatten_metrics_row(
                label, "val", stack_res[key]["selected_val_metrics"], subset_desc="lightcurve_matched"
            )
        )

    canonical_benchmarks: dict[str, Any] = {}
    for raw_name, entry in stack_res["benchmarks"].items():
        rows.append(
            flatten_metrics_row(raw_name, "test", entry["metrics"], subset_desc="lightcurve_matched")
        )
        canon = _CANONICAL_BENCHMARK_KEYS.get(raw_name, raw_name)
        canonical_benchmarks[canon] = entry

    if is_small_sample:
        for row in rows:
            row["status"] = "small-sample, exploratory"

    details = {
        "plain_stack": _serialize_meta_result(stack_res["plain_stack"]),
        "sq_hma": _serialize_meta_result(stack_res["sq_hma"]),
        "benchmarks": canonical_benchmarks,
    }
    return rows, details


def _persist_phase6_artifacts(
    meta_bundle: Any,
    stack_res: dict[str, Any],
    y_val: np.ndarray,
    csv_path: Path,
    json_path: Path,
) -> pd.DataFrame:
    """Save Phase 6 meta-models, OOF arrays, metrics bundle, and confusion matrices."""
    joblib.dump(stack_res["plain_stack"]["selected_model"], config.MODELS_DIR / "plain_stack_meta.joblib")
    joblib.dump(stack_res["sq_hma"]["selected_model"], config.MODELS_DIR / "sq_hma_meta.joblib")
    np.savez(
        config.EMBED_DIR / "oof_meta_bundle.npz",
        Z_train_oof_plain=meta_bundle.Z_train_oof_plain,
        Z_val_plain=meta_bundle.Z_val_plain,
        Z_test_plain=meta_bundle.Z_test_plain,
        Z_train_oof_sqhma=meta_bundle.Z_train_oof_sqhma,
        Z_val_sqhma=meta_bundle.Z_val_sqhma,
        Z_test_sqhma=meta_bundle.Z_test_sqhma,
        E_oof_train=meta_bundle.E_oof_train,
        E_val=meta_bundle.E_val,
        E_test=meta_bundle.E_test,
    )
    p4_json = config.TABLES_DIR / "phase4_cnn.json"
    is_small = bool(
        p4_json.exists() and json.loads(p4_json.read_text(encoding="utf-8")).get("small_sample_exploratory")
    )
    rows, details = _build_phase6_outputs(meta_bundle, stack_res, y_val, is_small)
    df = save_metrics_bundle(rows, details, csv_path, json_path)

    for key, label, stem in (
        ("plain_stack", "Plain Stack", "phase6_plain_stack_confusion_matrix"),
        ("sq_hma", "SQ-HMA", "phase6_sq_hma_confusion_matrix"),
    ):
        test_m = stack_res[key]["test_metrics"]
        sel = stack_res[key]["selected_name"]
        plot_confusion_matrices(
            np.asarray(test_m["confusion_matrix"], dtype=int),
            np.asarray(test_m["confusion_matrix_normalized"], dtype=float),
            CLASS_NAMES,
            title=f"{label} [{sel}] (Test)",
            stem=stem,
        )
    return df


def run_phase6(force: bool = False) -> pd.DataFrame:
    """Execute Phase 6 OOF stacking, Plain Stack vs. SQ-HMA comparison, and plotting."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    csv_path = config.TABLES_DIR / "phase6_stack.csv"
    json_path = config.TABLES_DIR / "phase6_stack.json"
    if not force and _outputs_ready():
        logger.info("Phase 6 outputs already exist; skipping (use --force to regenerate).")
        return pd.read_csv(csv_path)

    tab_npz = np.load(config.DATA_PROCESSED / "splits_arrays.npz", allow_pickle=False)
    lc_npz = np.load(config.DATA_PROCESSED / "lightcurve_dataset.npz", allow_pickle=False)
    aligned = _align_tab_and_lc(tab_npz, lc_npz)

    meta_bundle = build_oof_meta_features(
        X_tab_train=aligned["X_tab_train"], X_lc_train=aligned["X_lc_train"], y_train=aligned["y_train"],
        X_tab_val=aligned["X_tab_val"], X_lc_val=aligned["X_lc_val"],
        X_tab_test=aligned["X_tab_test"], X_lc_test=aligned["X_lc_test"],
        seed=config.SEED, n_splits=5,
    )
    stack_res = evaluate_stack_tier(
        meta_bundle, aligned["y_train"], aligned["y_val"], aligned["y_test"],
        seed=config.SEED, n_resamples=1000,
    )
    df = _persist_phase6_artifacts(meta_bundle, stack_res, aligned["y_val"], csv_path, json_path)
    logger.info(
        "Phase 6 complete: Plain=%s, SQ-HMA=%s",
        stack_res["plain_stack"]["selected_name"], stack_res["sq_hma"]["selected_name"],
    )
    return df


def main() -> None:
    """Parse CLI arguments and run Phase 6 stacking tier."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 6 5-fold OOF Stack and SQ-HMA.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they exist.")
    args = parser.parse_args()
    run_phase6(force=args.force)


if __name__ == "__main__":
    main()
