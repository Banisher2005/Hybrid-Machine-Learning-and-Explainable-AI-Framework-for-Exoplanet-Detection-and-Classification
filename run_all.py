"""End-to-end orchestrator executing Phases 1-8 sequentially with gate checks."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

import config

logger = logging.getLogger(__name__)


def _check_paths_exist(phase: int, paths: list[Path]) -> None:
    """Verify all required gate artifacts for a phase exist on disk."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Phase {phase} gate failed — missing artifacts: {missing}")


_PHASE_GATES: dict[int, list[Path]] = {
    1: [
        config.DATA_INTERIM / "cleaned_koi.parquet",
        config.DATA_INTERIM / "koi_index.parquet",
        config.PREPROC_DIR / "feature_names.json",
        config.TABLES_DIR / "leakage_audit.csv",
        config.TABLES_DIR / "phase1_summary.json",
    ],
    2: [
        config.DATA_PROCESSED / "splits_arrays.npz",
        config.PREPROC_DIR / "split_indices.npz",
        config.PREPROC_DIR / "imputer.joblib",
        config.PREPROC_DIR / "scaler.joblib",
        config.TABLES_DIR / "phase2_summary.json",
    ],
    3: [
        config.TABLES_DIR / "phase3_baselines.csv",
        config.TABLES_DIR / "phase3_baselines.json",
        config.MODELS_DIR / "rf_baseline.joblib",
        config.MODELS_DIR / "xgb_baseline.joblib",
    ],
    4: [
        config.MODELS_DIR / "cnn_lightcurve.keras",
        config.EMBED_DIR / "embeddings.parquet",
        config.DATA_PROCESSED / "lightcurve_dataset.npz",
        config.TABLES_DIR / "phase4_cnn.csv",
        config.TABLES_DIR / "phase4_cnn.json",
    ],
    5: [
        config.TABLES_DIR / "phase5_queue.csv",
        config.TABLES_DIR / "phase5_queue_delta.csv",
        config.MODELS_DIR / "queue_rf.joblib",
        config.MODELS_DIR / "queue_xgb.joblib",
    ],
    6: [
        config.TABLES_DIR / "phase6_stack.csv",
        config.TABLES_DIR / "phase6_stack.json",
        config.MODELS_DIR / "plain_stack_meta.joblib",
        config.MODELS_DIR / "sq_hma_meta.joblib",
    ],
    7: [
        config.TABLES_DIR / "phase7_xai_summary.json",
        config.TABLES_DIR / "xai_vs_astrophysics.csv",
        config.TABLES_DIR / "phase7_queue_collapsed_importance.csv",
    ],
    8: [
        config.TABLES_DIR / "master_benchmark.csv",
        config.TABLES_DIR / "master_benchmark.tex",
        config.FIGURES_DIR / "FIGURE_LIST.md",
        config.PAPER_DIR / "results_discussion.md",
        config.ROOT / "README.md",
        config.ROOT / "REPRODUCE.md",
    ],
}


def _verify_phase_gate(phase: int) -> None:
    """Run lightweight artifact and sanity gate checks after a phase completes."""
    _check_paths_exist(phase, _PHASE_GATES[phase])

    if phase == 1:
        summary = json.loads((config.TABLES_DIR / "phase1_summary.json").read_text(encoding="utf-8"))
        if len(summary.get("class_counts", {})) != 3:
            raise RuntimeError("Phase 1 gate failed: expected 3 target classes.")
    elif phase == 3:
        df3 = pd.read_csv(config.TABLES_DIR / "phase3_baselines.csv")
        test_acc = df3.loc[df3["split"] == "test", "accuracy"]
        if not test_acc.empty and float(test_acc.max()) >= 0.999:
            raise RuntimeError("Phase 3 gate failed: suspicious near-perfect accuracy indicates leakage.")
    elif phase == 4:
        emb_df = pd.read_parquet(config.EMBED_DIR / "embeddings.parquet")
        if emb_df.empty or not all(f"emb_{i}" in emb_df.columns for i in range(64)):
            raise RuntimeError("Phase 4 gate failed: embeddings.parquet missing expected 64-d columns.")
    logger.info("Phase %d gate passed.", phase)


def _run_phase_script(
    phase: int,
    force: bool,
    max_lc_objects: int | None,
) -> None:
    """Invoke `scripts/run_phase{N}.py` in an isolated subprocess."""
    script_path = config.ROOT / "scripts" / f"run_phase{phase}.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing phase script: {script_path}")

    cmd = [sys.executable, str(script_path)]
    if force:
        cmd.append("--force")
    if phase == 4 and max_lc_objects is not None:
        cmd.extend(["--max-objects", str(max_lc_objects)])

    logger.info("Running Phase %d: %s", phase, " ".join(cmd))
    subprocess.run(cmd, cwd=str(config.ROOT), check=True)
    _verify_phase_gate(phase)


def run_pipeline(
    from_phase: int = 1,
    to_phase: int = 8,
    force: bool = False,
    max_lc_objects: int | None = None,
) -> None:
    """Execute Phases `from_phase`..`to_phase` sequentially with inter-phase gate checks."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)
    for phase in range(from_phase, to_phase + 1):
        _run_phase_script(phase, force=force, max_lc_objects=max_lc_objects)
    logger.info("Pipeline completed successfully (Phases %d-%d).", from_phase, to_phase)


def main() -> None:
    """Parse CLI arguments and run the full SQ-HMA pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run SQ-HMA Exoplanet Pipeline (Phases 1-8).")
    parser.add_argument("--force", action="store_true", help="Force recomputation of phase outputs.")
    parser.add_argument(
        "--max-lc-objects",
        type=int,
        default=None,
        help="Optional cap on Phase 4 KOI light-curve targets.",
    )
    parser.add_argument("--from-phase", type=int, default=1, choices=range(1, 9), help="Start phase (1-8).")
    parser.add_argument("--to-phase", type=int, default=8, choices=range(1, 9), help="End phase (1-8).")
    args = parser.parse_args()
    if args.from_phase > args.to_phase:
        parser.error("--from-phase must be <= --to-phase")
    run_pipeline(
        from_phase=args.from_phase,
        to_phase=args.to_phase,
        force=args.force,
        max_lc_objects=args.max_lc_objects,
    )


if __name__ == "__main__":
    main()
