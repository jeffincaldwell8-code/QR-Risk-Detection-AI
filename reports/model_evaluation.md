# QCRCL — Day 4 Baseline ML Model Evaluation Report

> **Model Version:** `1.0.0-day4-baseline`
> **Status:** Baseline URL classifier only — **NOT the final QCRCL research novelty**.

---

## 1. Dataset & Split Verification

- **Source:** PhiUSIIL Phishing URL Dataset (UCI ID `967`, CC BY 4.0)
- **Label Convention:** `0 = Benign`, `1 = Phishing`
- **Training Set:** `187,344` rows (`107,879` Benign, `79,465` Phishing)
- **Held-Out Test Set:** `46,836` rows (`26,970` Benign, `19,866` Phishing)
- **Duplicate Canonical URL Overlap (Train vs Test):** `0`
- **Input Features:** `32` (`30` numerical/binary + `2` categorical)
- **Excluded Identifier Columns:** `url`, `label`, `label_name`, `source`
- **Leakage Prevention:** All scaling and encoding steps are wrapped inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects fitted strictly on the training set.

---

## 2. Held-Out Test Set Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Infer (ms/1k) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9958 | 0.9993 | 0.9908 | 0.9950 | 0.9983 | 0.9986 | 0.0005 | 0.0092 | 2.16 | 1.64 |
| Random Forest | 0.9948 | 0.9987 | 0.9889 | 0.9938 | 0.9986 | 0.9989 | 0.0010 | 0.0111 | 12.31 | 3.50 |
| HistGradientBoosting *(selected)* | 0.9967 | 0.9977 | 0.9945 | 0.9961 | 0.9990 | 0.9991 | 0.0017 | 0.0055 | 3.44 | 2.90 |

### Why Recall and False Positives Matter
- **False Negatives (Missed Phishing):** Missing a malicious QR URL can expose users directly to credential theft, malware, or payment fraud. High **phishing recall** is therefore essential.
- **False Positives (Flagged Benign Sites):** Incorrectly warning users about legitimate websites causes alert fatigue and erodes user trust in the security tool.

---

## 3. Selected Model & Rationale

- **Selected Model:** **HistGradientBoosting**
- **Selection Rationale:** Selected 'HistGradientBoosting' using the multi-criteria baseline score (0.40*F1 + 0.30*Recall + 0.20*Precision + 0.10*(1-FPR) = 0.9962). On the held-out test set it achieved Phishing Recall=0.9945, Precision=0.9977, F1=0.9961, FPR=0.0017, ROC-AUC=0.99899, and inference speed=2.90 ms per 1,000 URLs.

### Confusion Matrix (`HistGradientBoosting`)

| | Predicted Benign (`0`) | Predicted Phishing (`1`) |
| :--- | ---: | ---: |
| **Actual Benign (`0`)** | TN = `26,925` | FP = `45` |
| **Actual Phishing (`1`)** | FN = `109` | TP = `19,757` |

### Top Influential Features (`HistGradientBoosting`)

- `HistGradientBoostingClassifier` does not expose `.feature_importances_` natively in scikit-learn; permutation importance or tree-based importances from the Random Forest / Logistic Regression runs are available in `models/model_metadata.json`.

---

## 4. Critical Sanity Check — Out-of-Distribution (OOD) Structural Bias Finding

Although held-out test metrics on PhiUSIIL are very high (`0.9967` accuracy, `0.9961` F1), **manual sanity checks on realistic deep-linked URLs exposed a major dataset-composition bias**:

| Test URL (Synthetic / Benign-Style) | ML Prediction | Estimated `p(phishing)` |
| :--- | :--- | ---: |
| `https://www.example.org` | Benign | `0.0003` |
| `https://www.example.org/research/paper` | Phishing *(false positive!)* | `1.0000` |
| `https://karunya.edu.in/research` | Phishing *(false positive!)* | `0.9999` |
| `https://bit.ly/3example` | Phishing | `1.0000` |
| `http://paypal.secure-verify.example.xyz/login/update` | Phishing | `1.0000` |
| `http://192.0.2.45:8080/portal/login` | Phishing | `1.0000` |
| `https://trusted.example.com@malicious.example.net/signin` | Phishing | `1.0000` |

**Why this happens:** In PhiUSIIL (UCI 967), almost all legitimate samples are bare root homepages (`https://www.domain.com` with `path_segment_count == 0`), whereas phishing samples commonly contain paths and subdomains. Therefore, **the high held-out test score does NOT imply real-world generalization** on normal deep-linked websites (e.g., university pages, articles, or payment links). This strongly motivates **cross-dataset training/evaluation** and the proposed **QCRCL** context-route consistency framework.

---

## 5. HTTPS Shortcut Bias Ablation Check

Because Day 3 revealed a strong negative correlation (`-0.6172`) between `uses_https` and phishing labels in PhiUSIIL, we trained an ablation copy of **HistGradientBoosting** dropping `uses_https` and `scheme`:

| Variant | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | FNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Features (HistGradientBoosting) | 0.9967 | 0.9977 | 0.9945 | 0.9961 | 0.9990 | 0.0017 | 0.0055 |
| No HTTPS/Scheme (HistGradientBoosting (No HTTPS/Scheme)) | 0.9938 | 0.9940 | 0.9913 | 0.9927 | 0.9986 | 0.0044 | 0.0087 |

This gap illustrates how much the baseline relies on transport-scheme signals present in PhiUSIIL — an important limitation since modern phishing URLs frequently deploy HTTPS.

---

## 6. Visualizations

- `reports/confusion_matrix.png`
- `reports/model_comparison.png`

---

## 7. Limitations & Production Caveat

- **Not production-ready:** This is a baseline single-dataset academic experiment.
- **Temporal & source bias:** PhiUSIIL represents a 2023/2024 web URL snapshot, not live mobile QR lures (shorteners, UPI, PDF redirects). Cross-dataset evaluation is recommended in future phases.
- **Offline lexical features only:** Does not inspect live webpage content, redirect chains, TLS certificates, or surrounding QR visual/OCR context.
- **Baseline only:** The proposed **QCRCL** novelty (Context-Route Consistency Learning with mismatch-based training) has **not** been implemented yet and will be benchmarked against this Day 4 baseline.
