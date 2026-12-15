"""Download NASA Exoplanet Archive cumulative KOI table via TAP (no API key)."""
import sys
import urllib.request
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+*+from+cumulative+where+koi_disposition+is+not+null&format=csv"
)
TARGET = config.SUPERDATASET_DIR / "koi_cumulative.csv"


def main() -> None:
    config.ensure_dirs()
    force = "--force" in sys.argv
    if TARGET.exists() and TARGET.stat().st_size > 1_000_000 and not force:
        print(f"Cached dataset found: {TARGET} ({TARGET.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"Downloading KOI cumulative table -> {TARGET}")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(TARGET, "wb") as f:
            f.write(resp.read())
        print(f"Saved {TARGET.stat().st_size / 1e6:.2f} MB")

    with open(TARGET, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split(",")
        rows = sum(1 for _ in f)

    print(f"Rows (excluding header): {rows}")
    for col in ("koi_disposition", "kepoi_name", "kepid"):
        print(f"Header has '{col}': {col in header}")


if __name__ == "__main__":
    main()
