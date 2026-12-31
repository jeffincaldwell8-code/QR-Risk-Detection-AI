# Day 9 — QCRCL Experimental Model Evaluation & Baseline Comparison

> **Model:** `Decision Tree` (`0.1.0-day9-experimental-synthetic`)
> **Test Set:** `data/processed/qcrcl_test.csv` (`58` grouped synthetic context-route pairs; `0` group-family overlap with Train/Val)
> **CRITICAL HONESTY WARNING:** This dataset is **100% controlled synthetic** (RFC 2606 domains). These numbers measure pipeline consistency-learning capability ONLY and **must NOT be reported as real-world phishing detection accuracy**.

---

## 1. Comparative Results (Same Synthetic Locked Test Set: `58` Pairs)

| System | Accuracy | Precision (Match) | Recall (Match) | F1 (Match) | Mismatch Recall (`0`) | FPR | FNR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Day 5 URL-Only Phishing Model *(proxy)* | `0.3966` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `1.0000` | `0.6894` |
| B. Day 8 Rule-Based QCRCL Consistency | `0.9138` | `1.0000` | `0.8571` | `0.9231` | `1.0000` | `0.0000` | `0.1429` | `0.9565` |
| **C. Day 9 QCRCL ML Consistency (`Decision Tree`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`0.0000`** | **`1.0`** |
| D. Combined (Alert if Phishing OR Mismatch) | `0.3966` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | `1.0000` | N/A |

*Note on System A:* The Day 5 URL-only model was trained on PhiUSIIL (which flags URLs with paths as phishing). Evaluating it against synthetic context-route pairs is **only** an illustration showing that URL features have zero access to the advertised QR context (`context_text`). Phishing classification and context-route mismatch classification remain **separate tasks**.

---

## 2. QCRCL ML Confusion Matrix (`Decision Tree`)

| | Predicted Mismatch (`0`) | Predicted Match (`1`) |
| :--- | ---: | ---: |
| **Actual Mismatch (`0`)** | TN = `23` | FP = `0` |
| **Actual Match (`1`)** | FN = `0` | TP = `35` |

---

## 3. Interpretation & Does QCRCL Add Value?

- **Complementary Signal:** Unlike the URL-only model (which never reads the QR poster context or compares it against HTML purpose/behavior), QCRCL specifically distinguishes *compatible* pairs (e.g., *Education ↔ Campus Login*) from *unexpected mismatches* (e.g., *Event registration ↔ Banking credentials*).
- **Combined Alert Caution:** Simply OR-ing the Day 5 URL model with QCRCL increases false alarms on benign deep-path URLs because of PhiUSIIL's root-homepage bias. A future validated study should fuse calibrated models on **real** paired data.
- **No Claim of Scientific Proof:** High accuracy on controlled synthetic pairs does **not** prove generalization to real-world adversarial QR phishing posters.

---

## 4. Visualizations

- `reports/day9_qcrcl_confusion_matrix.png`
- `reports/day9_qcrcl_model_comparison.png`
