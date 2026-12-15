# Reproduction Guide

- **Global Seed:** `config.SEED = 42` (Python, NumPy, TensorFlow, scikit-learn, XGBoost, SMOTE, CV splits).
- **Figure Resolution:** `config.FIG_DPI = 300` (300 DPI PNG + PDF).

## Exact Verification & Test Commands
```powershell
.venv\Scripts\python.exe scripts/verify_env.py
.venv\Scripts\python.exe -m pytest -q
```

## Environment Pins (`requirements.txt`)
```text
# --- Core scientific stack ---
numpy==1.26.4
scipy==1.12.0
pandas==2.2.2
pyarrow==15.0.2
joblib==1.4.2

# --- Classical ML ---
scikit-learn==1.4.2
xgboost==2.0.3
imbalanced-learn==0.12.2

# --- Deep learning (install on Kaggle only) ---
# tensorflow==2.15.0

# --- Explainability ---
shap==0.45.0

# --- Astronomy ---
astropy==6.0.1
astroquery==0.4.7
lightkurve==2.4.2

# --- Visualization ---
matplotlib==3.8.4
seaborn==0.13.2

# --- Data download / notebooks ---
kaggle==1.6.14
jupyterlab==4.1.8
tqdm==4.66.4
```

## Directory Layout
- `src/`: Modular pipeline components (`metrics.py`, `plotting.py`, `cnn_model.py`, `queue_tier.py`, `stack_tier.py`, `xai.py`, `phase8_report.py`).
- `scripts/`: CLI entrypoints (`verify_env.py`, `download_kaggle.py`, `download_koi.py`).
- `results/tables/`: Phase CSV/JSON metrics, `master_benchmark.csv`, `master_benchmark.tex`, `xai_vs_astrophysics.csv`.
- `results/figures/`: 300 DPI PNG/PDF figures and `FIGURE_LIST.md`.
- `paper/`: Generated IEEE draft (`results_discussion.md`).
- `tests/`: Automated pytest smoke, leakage, and Phase 8 verification suites.
