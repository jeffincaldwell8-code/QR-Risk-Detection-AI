# Day 3 Progress Report — QCRCL

**Date:** December 25, 2026
**Phase:** Dataset Collection, Preparation, and ML Pipeline Foundation

## Completed
- Downloaded and verified **PhiUSIIL Phishing URL Dataset** (UCI ID `967`, CC BY 4.0, `235,795` raw rows, `56` columns) into `data/raw/`.
- Explicitly verified and remapped original labels (`1 = Legitimate`, `0 = Phishing`) to project convention (`0 = Benign`, `1 = Phishing`).
- Implemented [modules/dataset_preprocessor.py](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/modules/dataset_preprocessor.py) reusing Day 2's `modules/url_feature_extractor.py` (30 numeric/binary + 2 categorical features = **32 features**).
- Cleaned dataset to **234,180** unique URLs (`134,849` Benign, `99,331` Phishing; `1,613` duplicates removed; `2` conflicting-label URLs removed).
- Created reproducible stratified 80/20 split (`seed=42`): **187,344** train / **46,836** test, **0** duplicate URL overlap, train-only `StandardScaler` fit stored in `data/processed/dataset_summary.json`.
- Implemented [modules/dataset_analysis.py](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/modules/dataset_analysis.py) and generated 5 plots under `reports/plots/` plus [reports/dataset_report.md](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/reports/dataset_report.md).
- Integrated live **Dataset & ML Readiness** card into the Flask dashboard (no fake accuracy or prediction metrics).
- Added 8 Day 3 tests in [tests/test_dataset_preprocessing.py](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/tests/test_dataset_preprocessing.py).

## Key Findings for Day 4
- Strong negative correlation between `uses_https` and `label` (`-0.6172`) — Day 4 should test both with and without `uses_https` (ablation) to avoid learning a trivial HTTPS shortcut, since modern phishing frequently uses HTTPS.
- Top positive phishing correlations: `domain_digit_count` (`+0.3455`), `path_segment_count` (`+0.3303`), `hyphen_count` (`+0.3053`), `domain_length` (`+0.2837`), `has_suspicious_domain_pattern` (`+0.2516`).

## Next Phase (Day 4)
- Train and compare baseline ML models (Logistic Regression, Random Forest, Gradient Boosting/XGBoost if installed) using `data/train/train_features.csv` and evaluate on `data/test/test_features.csv`.
- Include precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and feature importance + HTTPS ablation check.
- Save the selected model pipeline cleanly for optional live inference integration inside the Flask app.
