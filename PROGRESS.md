# Build Progress (SQ-HMA Exoplanet Project)

| Phase | Description | Status | Timestamp | Key Numbers / Notes |
|---|---|---|---|---|
| Phase 0 | Repo, Python 3.11 `.venv`, dependencies, Kaggle dataset & `verify_env.py` | DONE | 2026-12-15T10:43+05:30 | Python 3.11.9, TF 2.15.0, 7 CSVs in `data/raw/superdataset/` |
| Phase 1 | Data loading, schema & leakage audit, EDA | DONE | 2026-12-15T10:48+05:30 | 30,126 raw -> 9,564 unique KOIs (8,214 `kepid`); 57 features kept, 30 dropped |
| Phase 2 | Stratified 70/15/15 preprocessing & SMOTE | DONE | 2026-12-15T10:49+05:30 | `kepid`-grouped split: train=6,694 (SMOTE=10,161), val=1,435, test=1,435; max ratio diff 0.0047 pp |
| Phase 3 | RF & XGBoost baselines (5-fold CV + val/test) | DONE | 2026-12-15T10:51+05:30 | Test RF: Acc=0.7672, Macro-F1=0.7423, Conf-F1=0.8447; Test XGB: Acc=0.7889, Macro-F1=0.7588, Conf-F1=0.8582 |
| Phase 4 | Kepler light curves (MAST/STScI) + 1D CNN + embeddings | DONE | 2026-12-15T13:07+05:30 | 4,000/4,000 KOIs cached (0 failures; train=2,800, val=600, test=600); Test CNN Acc=0.6733, Macro-F1=0.5314, Conf-F1=0.8119 |
| Phase 5 | Queue tier (`EmbeddingQueue` + fused RF/XGBoost) | DONE | 2026-12-15T13:08+05:30 | Matched N=600 test: Queue-RF Acc=0.8600 (+0.0467), Conf-F1=0.9312 (+0.0308); Queue-XGB Acc=0.8733 (+0.0367), Conf-F1=0.9448 (+0.0295) |
| Phase 6 | Stack tier (5-fold OOF Plain Stack & SQ-HMA) | DONE | 2026-12-15T13:13+05:30 | LR selected on val: Plain Stack AUC=0.9313, Macro-F1=0.7326, Conf-P=0.9582; SQ-HMA AUC=0.9301, Macro-F1=0.7186, Conf-P=0.9582 |
| Phase 7 | Dual-layer XAI (SHAP + Grad-CAM / 1D saliency) | DONE | 2026-12-15T13:13+05:30 | CNN-embedding SHAP share=21.55% (rank 1); 13/15 top features match astrophysics priors; 6-curve Grad-CAM/saliency saved |
| Phase 8 | Master benchmark, accuracy-paradox, IEEE paper assets, `README.md`, `REPRODUCE.md`, `FINAL_REPORT.md` | DONE | 2026-12-15T13:15+05:30 | `master_benchmark.csv/.tex`, 22 IEEE figures + `FIGURE_LIST.md`, `paper/results_discussion.md`, `README.md`, `REPRODUCE.md`, `FINAL_REPORT.md` |
