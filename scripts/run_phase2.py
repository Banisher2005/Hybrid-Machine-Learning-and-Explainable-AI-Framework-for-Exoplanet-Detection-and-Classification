"""CLI entry point for Phase 2: Grouped stratified split, scaling, and SMOTE."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.phase2_preprocess import run_phase2


def main() -> None:
    """Parse CLI arguments and run Phase 2 pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 2 grouped preprocessing and SMOTE.")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if they already exist.")
    args = parser.parse_args()
    run_phase2(force=args.force)


if __name__ == "__main__":
    main()
