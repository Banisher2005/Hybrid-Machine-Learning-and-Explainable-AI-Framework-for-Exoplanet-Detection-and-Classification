# Engineering & Scientific Decisions Log

## D001 — Python 3.11 Isolated Virtual Environment + TensorFlow 2.15.0 (CPU)
- **Context:** System only had Python 3.15.0 installed and has an AMD Ryzen 5 5625U (no NVIDIA CUDA GPU). `Master_Prompt.md` requires Python 3.11 and Keras/TensorFlow 2.15.
- **Alternatives:** (a) Upgrade packages to Python 3.15 (breaks `tensorflow==2.15.0` and `numpy==1.26.4` pins), (b) Install Python 3.11.9 and create a project `.venv` with pinned versions + `tensorflow==2.15.0` (CPU) + `pytest`.
- **Decision:** Installed Python 3.11.9 and created `.venv` inside the repo with pinned `requirements.txt` plus `tensorflow==2.15.0` and `pytest`.

## D002 — Tabular Dataset Acquisition (`chandavandann/nasa-exoplanet-ml-superdataset`)
- **Context:** `Master_Prompt.md` references `scripts/download_kaggle.py`, which was absent from the repository, and `data/raw/superdataset/` was empty after clone. User provided Kaggle credentials (`kaggle.json`) and dataset slug `chandavandann/nasa-exoplanet-ml-superdataset`.
- **Alternatives:** (a) Use only `scripts/download_koi.py` (9,564 KOI rows), (b) Download the Kaggle superdataset via `scripts/download_kaggle.py`.
- **Decision:** Created idempotent `scripts/download_kaggle.py` to download `chandavandann/nasa-exoplanet-ml-superdataset` into `data/raw/superdataset/` via `kaggle` CLI/API.

## D003 — Deduplication, `kepid` Join, Host-Star Grouped Split, and Leakage Audit
- **Context:** Inspection of `data/raw/superdataset/merged_exoplanet_superdataset.csv` revealed 30,126 rows caused by `Transiting_Planets_Table.csv` duplicating CONFIRMED KOIs up to 134x (`kepoi_name` has 9,564 unique values), while `merged_exoplanet_superdataset.csv` omitted `kepid`. `cumulative.csv` contains all 9,564 unique `kepoi_name` rows mapped cleanly to 8,214 unique `kepid` host stars.
- **Alternatives:** (a) Split at the row level ignoring duplicates/host stars (severe data leakage), (b) Deduplicate on `kepoi_name`, join `kepid` from `cumulative.csv`, and group train/val/test splits by `kepid`.
- **Decision:** Deduplicate `merged_exoplanet_superdataset.csv` on `kepoi_name` (`keep='first'`), left-join `kepid` from `cumulative.csv` (9,564 unique KOIs, 0 null `kepid`), perform a `kepid`-grouped stratified 70/15/15 split keeping val/test class ratios within 1.0 percentage point of the catalog, and drop all post-vetting/post-label leakage columns (`koi_pdisposition`, `koi_score`, `koi_fpflag_*`, `fpp_prob*`, `fpp_score`, `fpp_spec_occrate`, `fpp_secthresh`, `fpp_maxrad`, `pl_name`, `ra_confirmed`, `dec_confirmed`) plus any numeric column with single-feature OVR ROC-AUC > 0.85, >60% missingness, constant values, or metadata/IDs (`results/tables/leakage_audit.csv`).

## D004 — 3-Class Target Encoding (`CONFIRMED=0, CANDIDATE=1, FALSE POSITIVE=2`)
- **Context:** `src/metrics.py` defines `CLASS_NAMES = ["Confirmed", "Candidate", "False Positive"]` and `CONFIRMED_IDX = 0`, requiring integer class indices to match across all modeling and XAI phases.
- **Alternatives:** (a) Alphabetical encoding (`CANDIDATE=0`), (b) Map `CONFIRMED -> 0`, `CANDIDATE -> 1`, `FALSE POSITIVE -> 2`.
- **Decision:** Mapped `koi_disposition` as `{"CONFIRMED": 0, "CANDIDATE": 1, "FALSE POSITIVE": 2}` and persisted the canonical mapping in `artifacts/preprocessors/class_mapping.json`.

## D005 — Phase 4 Light-Curve Acquisition (4,000-Object Confirmed-Inclusive Subsample & STScI HTTP)
- **Context:** `lightkurve.search_lightcurve()` queries MAST Observations one KIC at a time (~55–70s latency per star), and downloading all 9,564 KOIs across all 17 quarters would take >10 hours and risk disk bloat on a 34 GB free drive.
- **Alternatives:** (a) Download all 9,564 KOIs sequentially via `search_lightcurve`, (b) Fetch Kepler `_llc.fits` directly from STScI's public HTTP archive (`archive.stsci.edu/pub/kepler/lightcurves/`) with `max_workers=4`, parse in memory with `astropy.io.fits` -> `lightkurve.KeplerLightCurve`, stitch 2–7 quarters (scaled by orbital period), and cache only compact 201-bin `.npz` files for a 4,000-KOI subsample including all 2,746 Confirmed KOIs.
- **Decision:** Chose (b), preserving all 2,746 Confirmed KOIs plus stratified Candidate (365) and False Positive (889) KOIs across exact Phase 2 splits, with zero raw FITS disk cache accumulation.
