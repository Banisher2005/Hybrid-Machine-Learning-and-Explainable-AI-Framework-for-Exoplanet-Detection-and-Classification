# MASTER PROMPT: Build the SQ-HMA Exoplanet Project Autonomously

## 0. OPERATING MODE
You are a senior ML engineer working **fully autonomously**. No human will answer questions during this run.
- Never ask for clarification. When something is ambiguous, pick the most defensible option, record it in `DECISIONS.md` (decision, alternatives, reason), and continue.
- Work phase by phase. Do not start phase N+1 until phase N's **gate checks** pass. If a gate fails, debug and fix (max 5 attempts per issue), then apply the fallback in section 9 and continue.
- Keep a running `PROGRESS.md` (phase, status, timestamp, key numbers) and a `RUN_LOG.md` for errors and fixes. Update both after every phase so the run can resume after a crash.
- Every script must be **resumable and idempotent**: skip work whose output artifact already exists, unless `--force` is passed.
- Run every script yourself and read the real output. Never claim success without running it.

## 1. SCIENTIFIC INTEGRITY (non-negotiable)
- **Never fabricate or hand-type any metric, table value, or figure.** Every number in the results tables, paper text, and README must be read programmatically from saved result files.
- Report negative or unexpected results honestly. If SQ-HMA does not beat the baselines, say so and analyze why.
- No placeholders, no TODOs, no stubbed functions, no mock data.
- Use only open, publicly downloadable data.

## 2. PROJECT
**Title:** "A Hybrid Machine Learning and Explainable AI Framework for Exoplanet Detection and Classification Using NASA Astronomical Data"
**Team:** Abhinav Kumar (CSE), Tanveer Singh Yadav (CSE), R. Aishwarya (ECE), SRM Institute of Science and Technology. Undergraduate minor project, IEEE-style paper.

**Problems addressed:**
1. The "accuracy paradox": CNNs score high accuracy but poor precision on the minority Confirmed class.
2. No head-to-head RF vs XGBoost vs CNN comparison on one NASA dataset.
3. Black-box models with no interpretability.

**Contributions:**
1. Benchmark RF, XGBoost, and a 1D CNN.
2. **SQ-HMA (Stack-Queue Hybrid Model Architecture):**
   - *Queue tier:* CNN embeddings from phase-folded light curves are enqueued, then dequeued and fused with tabular catalog features, then fed to RF/XGBoost.
   - *Stack tier:* out-of-fold probabilities from CNN, RF, XGBoost, and the Queue models are stacked, and a meta-learner (Logistic Regression and XGBoost, pick the better on validation) gives the final prediction.
3. Dual-layer XAI: SHAP for trees and Grad-CAM (or 1D saliency) for the CNN, checked against astrophysics (transit depth, period, SNR, duration, Teff).
4. Scientific utility report: test the accuracy paradox and prioritize precision/recall on the Confirmed class.

**Implement the "Queue" literally and honestly:** build a small `EmbeddingQueue` class (FIFO: enqueue CNN embeddings keyed by KOI ID, dequeue in order, and join to the tabular rows by ID). Be clear in the docs that this is a pipeline/data-flow abstraction, not a different learning algorithm.

## 3. ENGINEERING CONSTRAINTS
- Python 3.11. Keras/TensorFlow 2.15 only (no PyTorch). Pinned versions as in the existing `requirements.txt`.
- `SEED = 42` everywhere (python, numpy, TF, sklearn, xgboost, SMOTE, splits).
- All paths come from `config.py`. Modular code in `src/` with docstrings and type hints. No monolithic scripts. Thin CLI entry points in `scripts/`.
- Provide `run_all.py` (or a `Makefile`) that executes phases 1-8 in order, plus `python -m pytest` smoke tests for key functions (leakage check, shapes, embedding-ID alignment).
- Fixed `FIG_DPI = 300`; save figures as PNG (and PDF for the paper).
- Save each phase's metrics as CSV/JSON in `results/tables/` so later phases and the paper read from them.

## 4. ALREADY DONE (verify, don't redo)
Phase 0 exists: `requirements.txt`, folder structure, `config.py`, `scripts/download_kaggle.py`, `scripts/verify_env.py`. The environment is verified, with one CSV in `data/raw/superdataset/`. First re-run `verify_env.py`. If TensorFlow is missing or broken, fix it (likely a numpy/protobuf clash) before anything else.

## 5. PHASES

### PHASE 1: Data loading and EDA
- Locate the CSV. **Inspect the schema yourself** (columns, dtypes, uniques).
- Identify: the target/disposition column and its labels (map to 3 classes: Confirmed / Candidate / False Positive), the source/mission indicator if one exists (KOI/TCE/TESS), and the KOI ID or Kepler ID column. Log the mapping in `DECISIONS.md`.
- If the labels are not 3-class as expected, derive the closest valid 3-class target and document how.
- Drop columns with greater than 60% missing, constant columns, and non-numeric free text and IDs from the feature set (keep IDs in a separate index file).
- **LEAKAGE AUDIT (critical):** remove or flag any column that encodes the label or the vetting result, e.g. disposition/pdisposition columns, disposition scores, false-positive flag columns (`fpflag`-style), comments, or anything derived from the label. Write `results/tables/leakage_audit.csv` listing every dropped column and why. Test for suspicious features by checking whether any single feature gives near-perfect AUC, and drop it.
- Outputs: class distribution table and bar chart, missing-value report, top-20 features correlated with the target, correlation heatmap of top features, distribution plots of key features, cleaned dataset in `data/interim/` (parquet) and a feature-name list.
- **Gate:** the cleaned file loads, the target has 3 classes, there are no label-leaking columns, and all plots are saved.

### PHASE 2: Preprocessing
- Stratified 70/15/15 train/val/test split on the target (ID-level, so no object appears in two splits).
- Median imputer and StandardScaler **fit on train only**. SMOTE **on the training split only**, after scaling. Keep an un-resampled copy of train for fair CV and stacking.
- Save: split indices, imputer, scaler, feature names, class mapping, SMOTE'd train arrays, to `artifacts/preprocessors/` and `data/processed/`.
- **Gate:** a pytest confirms zero index overlap between splits, that val/test class ratios match the original within 1 percentage point, and that the imputer and scaler statistics came from train only.

### PHASE 3: Baselines
- RandomForest(n_estimators=500, max_depth=20) and XGBoost(n_estimators=300, learning_rate=0.05, max_depth=8), `random_state=42`.
- 5-fold stratified CV on the training data (SMOTE inside each fold via an imblearn Pipeline, never before the split), then final fit and evaluation on val and test.
- Metrics: accuracy, macro and weighted precision/recall/F1, ROC-AUC (one-vs-rest macro), **per-class precision/recall/F1 with the Confirmed class highlighted**, and confusion matrices (counts and row-normalized).
- Save models (`joblib`) and `results/tables/phase3_baselines.csv`.
- **Gate:** metrics files exist, and the test metrics are plausible (not 1.0 everywhere, which would indicate leakage, so re-audit Phase 1 if so).

### PHASE 4: CNN on light curves
- From the Phase 1 data, take the Kepler KOIs that have IDs (`kepid`/KOI). Use `lightkurve` to download Kepler long-cadence light curves from MAST (no API key). Include **resume and caching**: one cached file per KOI in `data/raw/lightcurves/`, retries with backoff (3 tries), a failure log, and parallelism of at most 4 workers. Stitch quarters, remove NaNs and outliers, and detrend (Savitzky-Golay or spline, with the transit masked if period/epoch are available in the tabular data). Phase-fold using the catalog period and epoch (`koi_period`, `koi_time0bk` or equivalents) and bin to **201 bins** (global view), normalized to median 1.
- Download as many as practical: target the full labeled Kepler set, but if downloads are too slow, fall back to a **stratified subsample of at least 2,000 objects, including all available Confirmed ones**, and document it. Keep only objects with valid curves.
- Model: Conv1D(32)-Conv1D(64)-Conv1D(128), kernel 5, ReLU, MaxPool after each, Dropout(0.3), Flatten, Dense(64, name="embedding"), Dense(3, softmax). Adam, class weights for imbalance, EarlyStopping and ReduceLROnPlateau on val loss, with seed fixed. Use the **same ID-level split assignment as Phase 2** for the objects that have curves, so no object crosses splits.
- Save the model (`.keras`), training curves, metrics (same set as Phase 3), and confusion matrix.
- Extract the 64-d penultimate embeddings for every curve into `artifacts/embeddings/embeddings.parquet` (columns: ID, split, emb_0..emb_63). **Warning: embeddings for train rows come from a model trained on those rows, which risks leakage downstream.** For stacking use out-of-fold embeddings or out-of-fold CNN probabilities (Phase 6); document how you handled this in `DECISIONS.md`.
- **Gate:** the model trained, the embedding file has the expected shape, and the IDs align with the tabular rows.

### PHASE 5: Queue tier
- Implement `EmbeddingQueue` (FIFO, keyed by ID). Enqueue the embeddings, dequeue and join to the tabular features by ID, and concatenate.
- Retrain RF and XGBoost with the same hyperparameters as Phase 3 on the fused matrix.
- **Fair comparison:** evaluate the Phase 3 baselines on the *same subset of objects that have light curves*, so the delta is apples-to-apples. Report both the baseline and Queue results, and the delta per metric, on that subset.
- Save `results/tables/phase5_queue.csv` and the delta table.
- **Gate:** the row counts match, there are no NaNs after fusion, and the delta table exists.

### PHASE 6: Stack tier
- Build **out-of-fold** class-probability predictions (5-fold stratified, same folds for every base model) from CNN, RF, XGBoost, and Queue-RF/Queue-XGB, on the training set. Base-model predictions on val/test come from models fit on the full train set.
- Meta-features = concatenated probabilities. Train the meta-learners (LogisticRegression and XGBoost) on the OOF meta-matrix. Choose the better on val **by macro-F1 and Confirmed-class F1**, then evaluate once on test.
- Also build **Plain Stack** (CNN+RF+XGB only, no Queue models) with the same procedure.
- Report SQ-HMA vs all individual models vs Plain Stack. Optionally add a paired bootstrap (1,000 resamples) 95% CI on the test metrics for the headline comparison.
- **Gate:** no test data was used in any fit or selection, with a pytest checking the OOF construction.

### PHASE 7: Explainable AI
- SHAP TreeExplainer on XGBoost (baseline and Queue-fused): beeswarm summary, bar importance, and dependence plots for the top 5 features. Use a fixed sample (e.g. 1,000 test rows) for speed. For the multiclass output, produce plots for the Confirmed class.
- Collapse the CNN embedding dims into a single "CNN-embedding" group when reporting fused-model importance, and report what share of total importance they take.
- Grad-CAM for the 1D CNN (last conv layer) on 6 sample curves (2 per class), showing the folded curve with a heatmap overlay. If Grad-CAM fails on the multiclass head, use 1D saliency and document it.
- Compare the top SHAP features against astrophysical expectations (transit depth, period, SNR/model SNR, duration, Teff, planet radius). Write a `results/tables/xai_vs_astrophysics.csv` with the feature, its SHAP rank, the expected physical role, and whether it agrees. Base this only on computed ranks.
- All plots at 300 DPI.

### PHASE 8: Results and paper assets
- `results/tables/master_benchmark.csv` and a LaTeX version: rows RF, XGBoost, CNN, Plain Stack, SQ-HMA; columns Accuracy, Precision, Recall, F1, AUC (macro), plus Confirmed-class Precision/Recall/F1. State clearly which subset/test set each row used.
- An accuracy-paradox analysis: compare accuracy vs Confirmed-class precision/recall for the CNN and others, with a figure.
- Figure list for the IEEE paper (architecture diagram of SQ-HMA drawn with matplotlib or graphviz, SHAP summary, confusion matrices, Grad-CAM, benchmark bar chart), saved to `results/figures/` with a `FIGURE_LIST.md` giving captions.
- Draft `paper/results_discussion.md` (IEEE style) where every number is filled in programmatically from the result files (use a template script). Discuss honestly: what worked, what didn't, limitations (class imbalance, subset size, leakage risks, mission differences between Kepler and TESS), and future work.
- Write `README.md` with setup, run order, and a results summary, and `REPRODUCE.md`.
- **Gate:** every number in the paper draft traces to a file in `results/tables/`.

## 6. DATA ACQUISITION
- Kaggle: if `~/.kaggle/kaggle.json` or the `KAGGLE_API_TOKEN` variable exists and the data is not already present, use it. The CSV is **already in `data/raw/superdataset/`**, so do not re-download.
- If anything needs credentials you don't have, do not stop. Use the fallback in section 9 and record it in `DECISIONS.md`.
- MAST needs no key. If there is no internet access, see the fallback below.

## 7. COMPUTE AWARENESS
- Detect GPU availability. On CPU only, keep the CNN small (as specified), use batch size 64, at most 40 epochs with early stopping, and parallelize sklearn with `n_jobs=-1`.
- Run no single command longer than your tool timeout. Run long downloads and training in the background with logs and poll for them, relying on the resume logic.

## 8. QUALITY BAR
- Type hints, docstrings, and logging (no stray prints). Functions under about 60 lines.
- `pytest` passes before the final report. Run `ruff` or `flake8` if installed.
- Final deliverable: the full repo, `PROGRESS.md` showing all phases complete, and a short `FINAL_REPORT.md` listing the headline results, every deviation from this spec, and any limitation a reviewer should know about.

## 9. FALLBACKS (apply automatically, and log in DECISIONS.md)
| Failure | Fallback |
|---|---|
| Light curves cannot be downloaded at scale, or there is no internet | Use whatever subset downloaded (minimum 500 objects with at least 100 Confirmed). If fewer, still complete Phase 4 on what exists, mark Phases 4-6 results as "small-sample, exploratory" in all outputs, and explain this clearly in the paper draft. Never synthesize light curves and present them as real. |
| CSV lacks a KOI/Kepler ID | Match the light curves via the Kepler-specific catalog columns available (e.g. name/number fields). If matching is impossible, build the Queue/Stack tiers on the tabular-only subset and say that the CNN branch could not be linked. |
| Grad-CAM fails | 1D saliency (gradient x input) |
| TF install broken and unfixable | Fix the numpy/protobuf pins first. If still broken, state that clearly and complete all non-CNN parts, leaving the CNN-dependent phases flagged as blocked. |
| A metric looks too good (about 1.0) | Treat it as leakage, re-run the audit, and fix before continuing. |

## 10. BEGIN
1. Read this file fully and create `PROGRESS.md` and `DECISIONS.md`.
2. Re-verify Phase 0.
3. Execute Phases 1 to 8 in order, honoring the gates.
4. Finish with `FINAL_REPORT.md`.
Do not stop until all phases are complete or are explicitly marked blocked with a reason.