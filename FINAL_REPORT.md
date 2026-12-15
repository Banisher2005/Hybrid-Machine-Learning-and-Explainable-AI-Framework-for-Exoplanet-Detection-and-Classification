# Final Project Report — SQ-HMA Exoplanet Detection & Classification

**Project:** A Hybrid Machine Learning and Explainable AI Framework for Exoplanet Detection and Classification Using NASA Astronomical Data  
**Environment:** Windows (CPU-only AMD Ryzen 5 5625U, 15.34 GB RAM), Python 3.11.9, TensorFlow 2.15.0, scikit-learn 1.4.2, XGBoost 2.0.3, SHAP 0.45.0, Lightkurve 2.4.2  
**Reproducibility:** `SEED = 42`, `FIG_DPI = 300`, 22/22 `pytest` tests passing, `ruff check` clean (excluding E501).

---

## 1. Headline Benchmark Results

All numbers below are read directly from `results/tables/master_benchmark.csv`, `results/tables/phase5_queue_delta.csv`, and `results/tables/phase6_stack.csv`:

| Model | Test Subset | N | Accuracy | Macro-F1 | Macro ROC-AUC | Confirmed P | Confirmed R | Confirmed F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RF | `full` | 1,435 | 0.7672 | 0.7423 | 0.9102 | 0.8447 | 0.8447 | 0.8447 |
| XGBoost | `full` | 1,435 | 0.7889 | 0.7588 | 0.9190 | 0.8500 | 0.8665 | 0.8582 |
| 1D CNN | `lightcurve_matched` | 600 | 0.6733 | 0.5314 | 0.7728 | 0.8283 | 0.7961 | 0.8119 |
| Queue-RF | `lightcurve_matched` | 600 | 0.8600 | 0.7311 | 0.9179 | 0.9428 | 0.9199 | 0.9312 |
| Queue-XGB | `lightcurve_matched` | 600 | **0.8733** | 0.7350 | 0.9240 | 0.9336 | **0.9563** | **0.9448** |
| Plain Stack (LR) | `lightcurve_matched` | 600 | 0.8417 | 0.7326 | **0.9313** | **0.9582** | 0.8908 | 0.9233 |
| SQ-HMA (LR) | `lightcurve_matched` | 600 | 0.8317 | 0.7186 | 0.9301 | **0.9582** | 0.8908 | 0.9233 |

### Apples-to-Apples Queue-Tier Ablation (`N = 600` Light-Curve-Matched Test Set)
From `results/tables/phase5_queue_delta.csv`:
- **RF -> Queue-RF:** Accuracy `0.8133 -> 0.8600` (`+0.0467`), Macro-F1 `0.7080 -> 0.7311` (`+0.0231`), Confirmed-F1 `0.9004 -> 0.9312` (`+0.0308`).
- **XGBoost -> Queue-XGB:** Accuracy `0.8367 -> 0.8733` (`+0.0367`), Macro-F1 `0.7304 -> 0.7350` (`+0.0047`), Confirmed-F1 `0.9154 -> 0.9448` (`+0.0295`).

### Dual-Layer XAI Summary (`results/tables/phase7_xai_summary.json` & `xai_vs_astrophysics.csv`)
- **Collapsed 64-d CNN Embeddings in Queue-XGBoost:** Rank **#1**, accounting for **21.55%** of total Confirmed-class mean `|SHAP|` importance.
- **Astrophysical Alignment:** **13 / 15** top-ranked Queue-XGBoost features align with transit astrophysics priors (transit duration uncertainties `koi_duration_err1/2`, planet radius `koi_prad`, insolation `koi_insol`, stellar `koi_steff_err2`, impact parameter `koi_impact`, SNR `koi_model_snr`, orbital period `fpp_koi_period`).
- **1D CNN Attribution (`phase7_cnn_gradcam.png`):** 5 of 6 sample curves used 1D Grad-CAM; 1 False Positive curve (`sample_index=443`) triggered the documented 1D gradient×input saliency fallback due to zeroed post-ReLU Grad-CAM activations.

---

## 2. Honest Scientific Findings & Deviations from Spec

1. **Kaggle Superdataset Deduplication & Leakage Removal (D003):**
   - `merged_exoplanet_superdataset.csv` contained **30,126 rows** due to a many-to-one merge with `Transiting_Planets_Table.csv` that duplicated `CONFIRMED` KOIs up to 134× (`kepoi_name` has only **9,564** unique objects). Deduplicating on `kepoi_name` and joining `kepid` from `cumulative.csv` yielded **9,564** unique KOIs across **8,214** unique host stars (`CONFIRMED=2,746`, `CANDIDATE=1,979`, `FALSE POSITIVE=4,839`).
   - Splitting was grouped by **`kepid`** so multi-planet KOIs around the same host star never cross train/val/test boundaries.
   - **30 columns** were removed (`leakage_audit.csv`), including `koi_score` (AUC `0.9711`), `koi_pdisposition`, `koi_fpflag_*`, Vespa FPP vetting outputs (`fpp_prob` AUC `0.8774`, `fpp_spec_occrate` AUC `0.8064`, etc.), post-label `pl_name`/`ra_confirmed`/`dec_confirmed`, and >60%-missing columns (`toi`, `ra_tess`, `dec_tess`, `koi_teq_err1/2`).

2. **Phase 4 Light-Curve Subsample & Direct STScI Fetch (D005):**
   - `lightkurve.search_lightcurve()` incurred ~55–70s per star latency on MAST Observations queries. Instead, Kepler `_llc.fits` quarters (2–7 quarters scaled by orbital period) were fetched directly from STScI's public archive (`archive.stsci.edu/pub/kepler/lightcurves/`) via `requests.Session` (max 4 workers) and parsed in memory via `astropy.io.fits` into `lightkurve.KeplerLightCurve`, saving only 201-bin `.npz` files (`0` raw FITS retained on disk).
   - **4,000 / 4,000** targeted KOIs succeeded (**0 failures**): all **2,746 Confirmed** KOIs plus stratified **365 Candidate** and **889 False Positive** KOIs (`train=2,800`, `val=600`, `test=600`).

3. **Why SQ-HMA Did Not Beat Every Baseline on Macro-F1 (Honest Negative Result):**
   - In Phase 6 (`lightcurve_matched`, `N=600`), **Plain Stack** and **SQ-HMA** (both selecting `LogisticRegression(class_weight="balanced")` on validation) achieved the **highest Macro ROC-AUC (`0.9313` / `0.9301`)** and **highest Confirmed Precision (`0.9582`)**, and boosted **Candidate recall to `0.6364` / `0.6545`** (vs. `0.40–0.53` for tree models).
   - However, on the same `N=600` strict 5-fold OOF evaluation (`phase6_stack.csv`), `SQ-HMA` (`Acc=0.8317`, `Macro-F1=0.7186`) trailed `Plain Stack` (`Acc=0.8417`, `Macro-F1=0.7326`) and the Phase 6 `RF` base model (`Acc=0.8667`, `Macro-F1=0.7497`), and in Phase 5 `Queue-XGB` led Accuracy (`0.8733`) and Confirmed-F1 (`0.9448`).
   - **Root causes:** (a) Confirmed-priority subsampling shifted the `lightcurve_matched` subset to **68.7% Confirmed** and only **9.17% Candidate** (`55` Candidate samples in test), making balanced `LogisticRegression` meta-learners over-predict the scarce Candidate class (lower Candidate precision `0.3564` vs `0.4677` for RF); (b) in Phase 5, `Queue-RF`/`Queue-XGB` used full-train Phase 4 CNN embeddings (in-sample on train), whereas Phase 6 strictly used 5-fold out-of-fold CNN embeddings (`E_oof_train`), removing optimistic train-embedding alignment (`Queue-XGB` test Acc `0.8733 -> 0.8517`).

4. **Missing `scripts/download_kaggle.py` & TensorFlow Comment in Original Repo:**
   - Added `scripts/download_kaggle.py` for `chandavandann/nasa-exoplanet-ml-superdataset` and installed `tensorflow==2.15.0` (CPU) + `pytest` + `ruff` in a Python 3.11.9 `.venv`.

---

## 3. Limitations & Next Steps

- **Subset Distribution Shift:** Prioritizing all 2,746 Confirmed KOIs within a 4,000-KOI subsample increased Confirmed prevalence relative to the 9,564-KOI catalog (`28.7% -> 68.7%`); downloading light curves for the remaining ~5,564 Candidate/False Positive KOIs would restore full-catalog proportions.
- **Kepler-Only Time Series:** TESS `toi`/`ra_tess`/`dec_tess` columns had >99% missingness in the deduplicated KOI catalog, so all CNN and multimodal evaluations cover Kepler targets only.
- **CPU Training:** Executed cleanly on CPU in ~6 minutes for Phases 5–8 after light-curve caching (~2h 4m for 4,000 MAST/STScI KOI curves).
