# Results and Discussion (IEEE Draft)

## IV. Experimental Setup and Dataset Summary

The raw catalog contained 30,126 records and 9,564 records after Phase 1 cleaning. Retained tabular feature dimensionality: 57. The Phase 1 leakage audit flagged/removed 30 label-leaking or diagnostic columns (`leakage_audit.csv`). ID-level stratified splitting yielded train=6,694, validation=1,435, and test=1,435 objects.

## V. Results

### A. Master Benchmark Comparison

| Model | Subset | N | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro ROC-AUC | Conf. P | Conf. R | Conf. F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF | full | 1435 | 0.7672 | 0.7388 | 0.7506 | 0.7423 | 0.9102 | 0.8447 | 0.8447 | 0.8447 |
| XGBoost | full | 1435 | 0.7889 | 0.7550 | 0.7640 | 0.7588 | 0.9190 | 0.8500 | 0.8665 | 0.8582 |
| 1D CNN | lightcurve_matched | 600 | 0.6733 | 0.6228 | 0.5483 | 0.5314 | 0.7728 | 0.8283 | 0.7961 | 0.8119 |
| Queue-RF | lightcurve_matched | 600 | 0.8600 | 0.7241 | 0.7389 | 0.7311 | 0.9179 | 0.9428 | 0.9199 | 0.9312 |
| Queue-XGB | lightcurve_matched | 600 | 0.8733 | 0.7453 | 0.7263 | 0.7350 | 0.9240 | 0.9336 | 0.9563 | 0.9448 |
| Plain Stack | lightcurve_matched | 600 | 0.8417 | 0.7247 | 0.7672 | 0.7326 | 0.9313 | 0.9582 | 0.8908 | 0.9233 |
| SQ-HMA | lightcurve_matched | 600 | 0.8317 | 0.7141 | 0.7557 | 0.7186 | 0.9301 | 0.9582 | 0.8908 | 0.9233 |

Across the 7 evaluated models in `master_benchmark.csv`, **Queue-XGB** achieved the highest overall accuracy (0.8733), **XGBoost** led on Macro-F1 (0.7588), and **Queue-XGB** achieved the highest Confirmed-class F1 (0.9448).
Paired bootstrap 95% confidence intervals (from `phase6_stack.json`): RF: Macro-F1 95% CI [0.6990, 0.7969], Confirmed-F1 95% CI [0.9190, 0.9532]; XGBoost: Macro-F1 95% CI [0.6731, 0.7722], Confirmed-F1 95% CI [0.9214, 0.9546]; 1D CNN: Macro-F1 95% CI [0.4909, 0.5814], Confirmed-F1 95% CI [0.7630, 0.8252]; Queue-RF: Macro-F1 95% CI [0.6670, 0.7677], Confirmed-F1 95% CI [0.9139, 0.9499]; Queue-XGB: Macro-F1 95% CI [0.6678, 0.7666], Confirmed-F1 95% CI [0.9114, 0.9476]; Plain Stack: Macro-F1 95% CI [0.6871, 0.7765], Confirmed-F1 95% CI [0.9040, 0.9416]; SQ-HMA: Macro-F1 95% CI [0.6722, 0.7627], Confirmed-F1 95% CI [0.9043, 0.9413].

### B. Queue-Tier Ablation

- **RF** (light-curve subset $N=600$): Accuracy 0.8133 -> 0.8600 ($\Delta=+0.0467$), Macro-F1 0.7080 -> 0.7311 ($\Delta=+0.0231$), Confirmed-F1 0.9004 -> 0.9312 ($\Delta=+0.0308$).
- **XGBoost** (light-curve subset $N=600$): Accuracy 0.8367 -> 0.8733 ($\Delta=+0.0367$), Macro-F1 0.7304 -> 0.7350 ($\Delta=+0.0047$), Confirmed-F1 0.9154 -> 0.9448 ($\Delta=+0.0295$).

### C. Stack-Tier and SQ-HMA Analysis

Plain Stack (LogisticRegression) achieved Macro-F1=0.7326 and Confirmed-F1=0.9233; SQ-HMA (LogisticRegression) achieved Macro-F1=0.7186 and Confirmed-F1=0.9233.

### D. Accuracy Paradox and Scientific Utility

The strongest accuracy paradox occurs for **Plain Stack**, which reaches overall accuracy 0.8417 while Confirmed-class precision is 0.9582 and Confirmed-class recall is 0.8908 (gap=-0.0491). High aggregate accuracy can mask minority Confirmed-class errors, underscoring why Confirmed-class F1 and precision/recall govern scientific follow-up utility.

### E. Dual-Layer XAI and Astrophysical Validation

In `xai_vs_astrophysics.csv`, 13/15 top ranked features align with transit astrophysics priors. Top contributors: CNN-embedding (64-d total) (rank 1, 21.55%), koi_duration_err1 (rank 2, 9.43%), koi_prad (rank 3, 5.50%), koi_duration_err2 (rank 4, 5.27%), koi_insol (rank 5, 4.06%).
Aggregating the CNN embedding dimensions in Queue-XGBoost accounts for 21.55% of total Confirmed-class mean |SHAP| importance.

## VI. Discussion, Limitations, and Future Work

1. **Class Imbalance and Subset Scope:** Evaluated subsets span full, lightcurve_matched. Light-curve availability restricts multimodal Queue and Stack models to Kepler targets with valid MAST light curves.
2. **Leakage Control:** Tabular scaling/imputation and SMOTE are confined strictly to training splits, and Stack meta-features rely on 5-fold out-of-fold predictions and embeddings.
3. **Mission Heterogeneity & Future Work:** Catalog features span heterogeneous mission pipelines (Kepler/KOI vs. TESS/TOI); future work should incorporate TESS Sector light curves, end-to-end multimodal pretraining, and calibrated uncertainty thresholds.
