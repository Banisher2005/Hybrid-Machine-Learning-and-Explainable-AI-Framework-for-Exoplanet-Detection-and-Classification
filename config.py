"""Central configuration: paths, seed, and reproducibility helpers."""
import os
import random
from pathlib import Path

import numpy as np

SEED = 42

ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
SUPERDATASET_DIR = DATA_RAW / "superdataset"
LIGHTCURVE_DIR = DATA_RAW / "lightcurves"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"

ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
PREPROC_DIR = ARTIFACTS / "preprocessors"
EMBED_DIR = ARTIFACTS / "embeddings"

RESULTS = ROOT / "results"
TABLES_DIR = RESULTS / "tables"
FIGURES_DIR = RESULTS / "figures"
PAPER_DIR = ROOT / "paper"

ALL_DIRS = [
    SUPERDATASET_DIR, LIGHTCURVE_DIR, DATA_INTERIM, DATA_PROCESSED,
    MODELS_DIR, PREPROC_DIR, EMBED_DIR, TABLES_DIR, FIGURES_DIR, PAPER_DIR,
]

FIG_DPI = 300


def ensure_dirs() -> None:
    """Create all project output directories if they do not exist."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and (if installed) TensorFlow seeds deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # type: ignore
        tf.random.set_seed(seed)
    except Exception:
        pass
