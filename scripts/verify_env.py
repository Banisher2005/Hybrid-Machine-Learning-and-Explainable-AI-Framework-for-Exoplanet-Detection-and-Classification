"""Sanity-check that the local environment is installed correctly."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

PACKAGES = [
    "numpy", "scipy", "pandas", "pyarrow", "sklearn", "xgboost", "imblearn",
    "tensorflow", "shap", "astropy", "lightkurve", "matplotlib", "seaborn", "pytest",
]


def check_imports() -> bool:
    ok = True
    for name in PACKAGES:
        try:
            mod = __import__(name)
            print(f"  [OK] {name:<12} {getattr(mod, '__version__', 'n/a')}")
        except Exception as e:
            ok = False
            print(f"  [FAIL] {name:<12} {type(e).__name__}: {e}")
    return ok


def check_reproducibility() -> None:
    import numpy as np
    config.set_global_seed()
    a = np.random.rand(3)
    config.set_global_seed()
    b = np.random.rand(3)
    print(f"  Seeded RNG reproducible: {bool((a == b).all())}")


def check_data() -> None:
    csvs = list(config.SUPERDATASET_DIR.rglob("*.csv"))
    print(f"  CSV files in {config.SUPERDATASET_DIR.relative_to(config.ROOT)}: {len(csvs)}")


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}")
    config.ensure_dirs()
    print("\nPackages:")
    all_ok = check_imports()
    print("\nReproducibility:")
    check_reproducibility()
    print("\nData:")
    check_data()
    print("\nRESULT:", "environment ready" if all_ok else "fix the failures above")
