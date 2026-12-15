"""CLI entry point for Phase 1: Data loading, leakage audit, and EDA."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.phase1_eda import run_phase1


def main() -> None:
    """Parse CLI arguments and run Phase 1 pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 1 data cleaning, leakage audit, and EDA.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they already exist.")
    args = parser.parse_args()
    run_phase1(force=args.force)


if __name__ == "__main__":
    main()
