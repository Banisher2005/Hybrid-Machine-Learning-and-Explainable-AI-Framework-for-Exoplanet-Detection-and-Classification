# IEEE Paper Figure List

Directory: `C:\Users\tanu\Projects\Hybrid-Machine-Learning-and-Explainable-AI-Framework-for-Exoplanet-Detection-and-Classification\results\figures`

| Figure | Filename | PDF Companion | IEEE Caption |
|---|---|---|---|
| Fig. 1 | `phase1_class_distribution.png` | `phase1_class_distribution.pdf` | Class distribution across Confirmed, Candidate, and False Positive dispositions in the cleaned NASA exoplanet catalog. |
| Fig. 2 | `phase1_correlation_heatmap.png` | `phase1_correlation_heatmap.pdf` | Pearson correlation heatmap of the top catalog features associated with exoplanet disposition. |
| Fig. 3 | `phase1_key_feature_distributions.png` | `phase1_key_feature_distributions.pdf` | Generated analysis figure: Phase1 Key Feature Distributions. |
| Fig. 4 | `phase3_rf_confusion.png` | `phase3_rf_confusion.pdf` | Generated analysis figure: Phase3 Rf Confusion. |
| Fig. 5 | `phase3_xgb_confusion.png` | `phase3_xgb_confusion.pdf` | Generated analysis figure: Phase3 Xgb Confusion. |
| Fig. 6 | `phase4_cnn_confusion_matrix.png` | `phase4_cnn_confusion_matrix.pdf` | Phase 4 1D CNN confusion matrices on the Kepler phase-folded light-curve test split. |
| Fig. 7 | `phase4_cnn_training_curves.png` | `phase4_cnn_training_curves.pdf` | Phase 4 1D CNN training and validation loss/accuracy curves across epochs with early stopping. |
| Fig. 8 | `phase5_queue_rf_confusion_matrix.png` | `phase5_queue_rf_confusion_matrix.pdf` | Phase 5 Queue-RF confusion matrices on the light-curve-matched test subset after FIFO embedding fusion. |
| Fig. 9 | `phase5_queue_xgb_confusion_matrix.png` | `phase5_queue_xgb_confusion_matrix.pdf` | Phase 5 Queue-XGB confusion matrices on the light-curve-matched test subset after FIFO embedding fusion. |
| Fig. 10 | `phase6_plain_stack_confusion_matrix.png` | `phase6_plain_stack_confusion_matrix.pdf` | Phase 6 Plain Stack (CNN + RF + XGBoost) meta-learner confusion matrices on the test split. |
| Fig. 11 | `phase6_sq_hma_confusion_matrix.png` | `phase6_sq_hma_confusion_matrix.pdf` | Phase 6 SQ-HMA (full 5-model OOF stack) meta-learner confusion matrices on the test split. |
| Fig. 12 | `phase7_baseline_xgb_shap_bar.png` | `phase7_baseline_xgb_shap_bar.pdf` | Phase 7 TreeSHAP mean |SHAP| feature importance for the baseline XGBoost model (Confirmed class). |
| Fig. 13 | `phase7_baseline_xgb_shap_beeswarm.png` | `phase7_baseline_xgb_shap_beeswarm.pdf` | Phase 7 TreeSHAP beeswarm summary for the baseline XGBoost model (Confirmed class). |
| Fig. 14 | `phase7_baseline_xgb_shap_dependence_top5.png` | `phase7_baseline_xgb_shap_dependence_top5.pdf` | Phase 7 TreeSHAP dependence plots for the top-5 baseline XGBoost features (Confirmed class). |
| Fig. 15 | `phase7_cnn_gradcam.png` | `phase7_cnn_gradcam.pdf` | Phase 7 1D CNN Grad-CAM / saliency attribution overlays across sample phase-folded light curves from all three classes. |
| Fig. 16 | `phase7_queue_collapsed_importance.png` | `phase7_queue_collapsed_importance.pdf` | Collapsed TreeSHAP importance comparing catalog features against the aggregated 64-d CNN-embedding group. |
| Fig. 17 | `phase7_queue_xgb_shap_bar.png` | `phase7_queue_xgb_shap_bar.pdf` | Phase 7 TreeSHAP mean |SHAP| feature importance for the Queue-XGBoost fused model (Confirmed class). |
| Fig. 18 | `phase7_queue_xgb_shap_beeswarm.png` | `phase7_queue_xgb_shap_beeswarm.pdf` | Phase 7 TreeSHAP beeswarm summary for the Queue-XGBoost fused model (Confirmed class). |
| Fig. 19 | `phase7_queue_xgb_shap_dependence_top5.png` | `phase7_queue_xgb_shap_dependence_top5.pdf` | Phase 7 TreeSHAP dependence plots for the top-5 Queue-XGBoost features (Confirmed class). |
| Fig. 20 | `phase8_accuracy_paradox.png` | `phase8_accuracy_paradox.pdf` | Accuracy paradox comparison of Overall Accuracy versus Confirmed-class Precision and Recall across evaluated models. |
| Fig. 21 | `phase8_benchmark_comparison.png` | `phase8_benchmark_comparison.pdf` | Multi-metric IEEE benchmark comparison (Accuracy, Macro-F1, Macro ROC-AUC, and Confirmed-F1) across all models. |
| Fig. 22 | `phase8_sq_hma_architecture.png` | `phase8_sq_hma_architecture.pdf` | End-to-end SQ-HMA hybrid architecture illustrating the Queue tier, 5-fold OOF Stack tier, and Dual-Layer XAI branches. |
