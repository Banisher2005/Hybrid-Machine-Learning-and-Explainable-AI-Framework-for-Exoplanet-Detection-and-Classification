# A Hybrid Machine Learning and Explainable AI Framework for Exoplanet Detection and Classification Using NASA Astronomical Data

**Team:** Abhinav Kumar (CSE), Tanveer Singh Yadav (CSE), R. Aishwarya (ECE), SRM Institute of Science and Technology. Undergraduate minor project, IEEE-style paper.

## Architecture Overview (SQ-HMA)
- **Tabular Baselines (Phase 3):** Random Forest and XGBoost with train-only SMOTE inside 5-fold CV.
- **1D CNN Light-Curve Branch (Phase 4):** `Conv1D(32/64/128)` on 201-bin phase-folded Kepler light curves producing 64-d penultimate embeddings.
- **Queue Tier (Phase 5):** Literal FIFO `EmbeddingQueue` aligning 64-d CNN embeddings with catalog features by object ID for `Queue-RF` and `Queue-XGB`.
- **Stack Tier (Phase 6):** 5-fold out-of-fold probability stacking (`Plain Stack` vs. 5-model `SQ-HMA`) with validation-selected Logistic Regression / XGBoost meta-learner.
- **Dual-Layer XAI (Phase 7):** TreeSHAP (tabular & fused) + 1D CNN Grad-CAM/saliency checked against transit astrophysics.

## Setup & Run Order
```powershell
.venv\Scripts\python.exe scripts/verify_env.py
.venv\Scripts\python.exe run_all.py
.venv\Scripts\python.exe -m pytest
```
Available scripts: `scripts/download_kaggle.py`, `scripts/download_koi.py`, `scripts/run_phase1.py`, `scripts/run_phase2.py`, `scripts/run_phase3.py`, `scripts/run_phase4.py`, `scripts/run_phase5.py`, `scripts/run_phase6.py`, `scripts/run_phase7.py`, `scripts/run_phase8.py`, `scripts/verify_env.py`.

## Master Benchmark Summary

| Model | Subset | N | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro ROC-AUC | Conf. P | Conf. R | Conf. F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF | full | 1435 | 0.7672 | 0.7388 | 0.7506 | 0.7423 | 0.9102 | 0.8447 | 0.8447 | 0.8447 |
| XGBoost | full | 1435 | 0.7889 | 0.7550 | 0.7640 | 0.7588 | 0.9190 | 0.8500 | 0.8665 | 0.8582 |
| 1D CNN | lightcurve_matched | 600 | 0.6733 | 0.6228 | 0.5483 | 0.5314 | 0.7728 | 0.8283 | 0.7961 | 0.8119 |
| Queue-RF | lightcurve_matched | 600 | 0.8600 | 0.7241 | 0.7389 | 0.7311 | 0.9179 | 0.9428 | 0.9199 | 0.9312 |
| Queue-XGB | lightcurve_matched | 600 | 0.8733 | 0.7453 | 0.7263 | 0.7350 | 0.9240 | 0.9336 | 0.9563 | 0.9448 |
| Plain Stack | lightcurve_matched | 600 | 0.8417 | 0.7247 | 0.7672 | 0.7326 | 0.9313 | 0.9582 | 0.8908 | 0.9233 |
| SQ-HMA | lightcurve_matched | 600 | 0.8317 | 0.7141 | 0.7557 | 0.7186 | 0.9301 | 0.9582 | 0.8908 | 0.9233 |
