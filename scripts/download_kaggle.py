"""Download the NASA Exoplanet ML Superdataset from Kaggle into data/raw/superdataset."""
import argparse
import logging
import sys
import zipfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

DATASET_SLUG = "chandavandann/nasa-exoplanet-ml-superdataset"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def download_superdataset(force: bool = False) -> list[Path]:
    """Download and extract the Kaggle superdataset CSV(s) idempotently."""
    config.ensure_dirs()
    existing_csvs = sorted(config.SUPERDATASET_DIR.glob("*.csv"))
    if existing_csvs and not force:
        logger.info("Cached superdataset CSV(s) found: %s", [p.name for p in existing_csvs])
        return existing_csvs

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    logger.info("Downloading Kaggle dataset %s -> %s", DATASET_SLUG, config.SUPERDATASET_DIR)
    api.dataset_download_files(
        DATASET_SLUG,
        path=str(config.SUPERDATASET_DIR),
        unzip=True,
        force=force,
        quiet=False,
    )

    for zf_path in config.SUPERDATASET_DIR.glob("*.zip"):
        logger.info("Extracting remaining archive %s", zf_path.name)
        with zipfile.ZipFile(zf_path, "r") as zf:
            zf.extractall(config.SUPERDATASET_DIR)
        zf_path.unlink()

    csvs = sorted(config.SUPERDATASET_DIR.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {config.SUPERDATASET_DIR} after download.")
    for p in csvs:
        logger.info("Ready: %s (%.2f MB)", p, p.stat().st_size / 1e6)
    return csvs


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Kaggle superdataset.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    args = parser.parse_args()
    download_superdataset(force=args.force)


if __name__ == "__main__":
    main()
