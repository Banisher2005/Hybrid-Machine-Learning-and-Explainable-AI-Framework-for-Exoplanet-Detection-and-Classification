# Build Progress (SQ-HMA Exoplanet Project)

| Phase | Description | Status | Timestamp | Key Numbers / Notes |
|---|---|---|---|---|
| Phase 0 | Repo, Python 3.11 `.venv`, dependencies, Kaggle dataset & `verify_env.py` | DONE | 2026-12-15T10:43+05:30 | Python 3.11.9, TF 2.15.0, 7 CSVs in `data/raw/superdataset/` |
| Phase 1 | Data loading, schema & leakage audit, EDA | DONE | 2026-12-15T10:48+05:30 | 30,126 raw -> 9,564 unique KOIs (8,214 `kepid`); 57 features kept, 30 dropped |
| Phase 2 | Stratified 70/15/15 preprocessing & SMOTE | DONE | 2026-12-15T10:49+05:30 | `kepid`-grouped split: train=6,694 (SMOTE=10,161), val=1,435, test=1,435; max ratio diff 0.0047 pp |
| Phase 3 | RF & XGBoost baselines (5-fold CV + val/test) | DONE | 2026-12-15T10:51+05:30 | Test RF: Acc=0.7672, Macro-F1=0.7423, Conf-F1=0.8447; Test XGB: Acc=0.7889, Macro-F1=0.7588, Conf-F1=0.8582 |
| Phase 4 | Kepler light curves (MAST) + 1D CNN + embeddings | IN PROGRESS | 2026-12-15T10:52+05:30 | Preparing Phase 4 light curve download + CNN training |
| Phase 5 | Queue tier (`EmbeddingQueue` + fused RF/XGBoost) | PENDING | - | Core module & tests ready (`src/queue_tier.py`) |
| Phase 6 | Stack tier (5-fold OOF Plain Stack & SQ-HMA) | PENDING | - | Core module & tests ready (`src/stack_tier.py`) |
| Phase 7 | Dual-layer XAI (SHAP + Grad-CAM / 1D saliency) | PENDING | - | Core module & tests ready (`src/xai.py`) |
| Phase 8 | Master benchmark, accuracy-paradox, IEEE paper assets, `README.md`, `REPRODUCE.md`, `FINAL_REPORT.md` | PENDING | - | Core module & tests ready (`src/phase8_report.py`) |
