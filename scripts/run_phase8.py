"""CLI entry point for Phase 8: Master benchmark, IEEE figures, paper draft, and docs."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.phase8_report import (
    build_master_benchmark,
    generate_figure_list,
    generate_paper_results_discussion,
    generate_readme_and_reproduce,
    plot_accuracy_paradox,
    plot_benchmark_comparison,
    plot_sqhma_architecture,
)

logger = logging.getLogger(__name__)


def _outputs_ready() -> bool:
    """Return True if all Phase 8 tables, figures, paper draft, and docs exist."""
    required = [
        config.TABLES_DIR / "master_benchmark.csv",
        config.TABLES_DIR / "master_benchmark.tex",
        config.FIGURES_DIR / "phase8_accuracy_paradox.png",
        config.FIGURES_DIR / "phase8_benchmark_comparison.png",
        config.FIGURES_DIR / "phase8_sq_hma_architecture.png",
        config.FIGURES_DIR / "FIGURE_LIST.md",
        config.PAPER_DIR / "results_discussion.md",
        config.ROOT / "README.md",
        config.ROOT / "REPRODUCE.md",
    ]
    return all(p.exists() for p in required)


def run_phase8(force: bool = False) -> pd.DataFrame:
    """Execute Phase 8 benchmark aggregation, reporting plots, and paper/doc generation."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    master_csv = config.TABLES_DIR / "master_benchmark.csv"
    if not force and _outputs_ready():
        logger.info("Phase 8 outputs already exist; skipping (use --force to regenerate).")
        return pd.read_csv(master_csv)

    master_df = build_master_benchmark()
    plot_accuracy_paradox(master_df)
    plot_benchmark_comparison(master_df)
    plot_sqhma_architecture()
    generate_figure_list()
    generate_paper_results_discussion()
    generate_readme_and_reproduce()
    logger.info("Phase 8 complete: %d benchmarked models.", len(master_df))
    return master_df


def main() -> None:
    """Parse CLI arguments and run Phase 8 reporting."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 8 master benchmark and paper asset generation.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they exist.")
    args = parser.parse_args()
    run_phase8(force=args.force)


if __name__ == "__main__":
    main()
