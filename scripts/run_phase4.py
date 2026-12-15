"""CLI entry point for Phase 4: Kepler light-curve processing and 1D CNN."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.phase4_lightcurves import run_phase4


def main() -> None:
    """Parse CLI arguments and run Phase 4 light-curve & 1D CNN pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Phase 4 light-curve pipeline and 1D CNN.")
    parser.add_argument("--force", action="store_true", help="Retrain CNN and recompute outputs.")
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download and re-process cached per-KOI light curves.",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=None,
        help="Optional cap on KOI targets (Confirmed priority + stratified remainder).",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Max CNN training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="CNN training batch size.")
    parser.add_argument("--max-workers", type=int, default=4, help="Max STScI download threads (<=4).")
    args = parser.parse_args()
    run_phase4(
        force=args.force,
        max_objects=args.max_objects,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        force_download=args.force_download,
    )


if __name__ == "__main__":
    main()
