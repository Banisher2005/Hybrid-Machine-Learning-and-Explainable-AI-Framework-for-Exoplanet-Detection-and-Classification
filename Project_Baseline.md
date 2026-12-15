# Project Definition & Synopsis

**Project Title:** A Hybrid Machine Learning and Explainable AI Framework for Exoplanet Detection and Classification Using NASA Astronomical Data

**Team Members:**
1. Abhinav Kumar (Department of CSE)
2. Tanveer Singh Yadav (Department of CSE)
3. R. Aishwarya (Department of ECE)

**Institution:** SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu

---

## 1. Problem Statement
Exoplanet detection using the transit method has produced thousands of candidate signals from missions like Kepler and TESS. However, distinguishing genuine exoplanets from false positives (eclipsing binaries, stellar variability, instrumental noise) remains a major challenge. Current machine learning approaches face four critical issues:

1. **Class Imbalance & The Accuracy Paradox:** Deep learning models (like CNNs) often achieve high overall accuracy but very poor precision on minority classes (confirmed planets), making them scientifically unreliable.
2. **Lack of Direct Comparisons:** Traditional ML (Random Forest, XGBoost) and Deep Learning (CNN) are rarely benchmarked head-to-head on a unified, multi-catalog NASA dataset.
3. **Black-Box Nature:** Most models do not provide interpretable explanations for their predictions, preventing astronomers from verifying if the model learned actual physics (e.g., transit depth) or spurious noise.
4. **Missed Complementarity [NEW]:** CNN excels at learning raw transit shapes from light curves but struggles with tabular generalization, while Random Forest/XGBoost excel at tabular catalog features but cannot read raw light curves. No unified architecture currently chains these two strengths together.

---

## 2. Aim & Objectives

**Aim:** To develop, compare, and explain a hybrid machine learning framework for exoplanet detection that balances high detection performance with scientific interpretability, while chaining deep and tree-based models using a Stack-Queue architecture.

**Specific Objectives:**
1. To benchmark **Random Forest (RF)**, **XGBoost**, and a **Convolutional Neural Network (CNN)** on NASA exoplanet data using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
2. To build a **Hybrid Stacked Ensemble** combining the three models and test if it improves recall for the minority "Confirmed Planet" class.
3. **[NEW]** To design a **Stack-Queue Hybrid Model Architecture (SQ-HMA)** that uses a queue-based sequential pipeline to feed CNN-extracted deep features into Random Forest/XGBoost, and a stacking meta-learner to combine their outputs.
4. To implement **Explainable AI (SHAP)** for tree-based models and **Grad-CAM** for CNN to identify key astrophysical features driving predictions.
5. To evaluate the **scientific utility** of the models by contrasting precision-recall trade-offs and validating feature importance against domain knowledge.

---

## 3. Proposed Methodology

### Phase 1: Data Acquisition & Preprocessing
- **Tabular Data:** NASA Exoplanet ML Superdataset (KOI, TCE, FPP, Confirmed Planets, TESS) containing 353 features.
- **Time-Series Data:** Kepler DR24 light curves for CNN training.
- **Preprocessing:** Median imputation for missing values, z-score normalization, stratified 70/15/15 train-val-test split, and SMOTE for class imbalance.

### Phase 2: Model Training & Benchmarking
- **Random Forest:** Ensemble of 500 decision trees (max depth 20).
- **XGBoost:** Gradient-boosted trees (300 estimators, learning rate 0.05).
- **CNN:** 3 convolutional layers (32, 64, 128 filters) + max-pooling + dense layers, trained on phase-folded light curves.

### Phase 3: Hybrid Ensemble — Two-Tier Design **[NEW]**

- **Tier 1 — Queue-Based Sequential Pipeline (CNN → RF/XGBoost):**
  - CNN acts as a **feature extractor** on phase-folded light curves; its penultimate dense layer representations (e.g., 128-dim deep embeddings) are **enqueued** as a feature stream.
  - These CNN-derived features are sequentially **dequeued** and merged with the tabular catalog features (transit depth, period, SNR, etc.).
  - Random Forest and XGBoost are then trained on this **fused feature queue** — giving the trees deep visual features they could never learn on their own.

- **Tier 2 — Stack-Based Ensemble (Meta-Learning):**
  - Predictions (probability vectors) from CNN, RF, XGBoost, and the Queue-model are **stacked** into a meta-feature matrix.
  - A meta-learner (Logistic Regression / XGBoost) is trained on the out-of-fold stacked predictions to produce the final classification.

- **Goal:** Combine CNN's strength in raw signal representation with RF/XGBoost's strength in tabular feature handling and interpretability — the "best of both worlds."

**Architecture Flow (Conceptual):**
```text
Light Curve ──► [CNN] ──► Deep Features (Queue) ──┐
                                                   ├──► [RF/XGBoost] ──► Predictions
Catalog Features (KOI/TCE/FPP/TESS) ──────────────┘            │
                                                               ▼
                                              [Stack Meta-Learner] ──► Final Class