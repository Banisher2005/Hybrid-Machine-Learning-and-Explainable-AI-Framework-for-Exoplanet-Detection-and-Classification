"""CLI entry point for Phase 3: Tabular Random Forest and XGBoost baselines."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.phase3_baselines import run_phase3


def main() -> None:
    """Parse CLI arguments and run Phase 3 baselines."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 3 Random Forest and XGBoost baselines.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they already exist.")
    args = parser.parse_args()
    run_phase3(force=args.force)


if __name__ == "__main__":
    main()
