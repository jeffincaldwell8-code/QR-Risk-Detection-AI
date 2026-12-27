# QCRCL — Day 5 Model Improvement & Evaluation Report

> **Model Version:** `2.0.0-day5-improved`
> **Selected Model:** **`Tuned Random Forest (42f)`** (`models/phishing_url_model.pkl`, `2.647 MB`)
> **Generated:** 2026-12-27 16:22:08 UTC
> **Status:** Improved baseline classifier — **NOT the final QCRCL novelty**.

---

## 1. Error Analysis Summary (from Day 4)

See [reports/day5_error_analysis.md](day5_error_analysis.md) for full samples.
- **Day 4 Test Errors:** `154` total (`45` FP, `109` FN) out of `46,836` URLs.
- **FP Pattern:** `100.0%` HTTPS, `0.0%` path segments, `31.1%` had `>1` subdomain, heavily concentrated on legitimate school/city/government multi-part TLDs (`.sch.uk`, `.edu.au`, `.ao.it`, `.hyogo.jp`).
- **FN Pattern:** `100.0%` HTTPS, `100.0%` bare-root (`0` path segments), `45.9%` `.com`, `97.2%` zero sensitive keywords.

---

## 2. Feature Extraction Improvements (32 → 42 features)

Added 10 offline, non-duplicate features to [modules/url_feature_extractor.py](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/modules/url_feature_extractor.py):
- `path_length`, `query_length`, `url_entropy`
- `domain_digit_ratio`, `url_special_char_ratio`
- `has_suspicious_path_or_query`, `has_suspicious_tld`, `is_institutional_tld`
- `max_consonant_run`, `has_www_prefix`

All 32 existing Day 2–4 features remain unchanged for full backwards compatibility.

---

## 3. Train / Validation / Locked-Test Methodology

- **Fit Train (`85%` of Day 3 Train):** `159,242` rows
- **Validation (`15%` of Day 3 Train):** `28,102` rows — **used exclusively for candidate comparison & selection**
- **Locked Test Set (Day 3 Test):** `46,836` rows — **evaluated ONCE after selection**
- **Canonical URL Overlap (Train vs Test):** `0`

### Validation Set Comparison (All 5 Candidates)

| Model | Val Acc | Val Prec | Val Rec | Val F1 | Val AUC | FPR | FNR | FP | FN | Composite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 4 Baseline (HistGB, 32f) | 0.99705 | 0.99765 | 0.99539 | 0.99651 | 0.99922 | 0.00173 | 0.00461 | 28 | 55 | 0.99658 |
| Logistic Regression (42f) | 0.99822 | 0.99992 | 0.99589 | 0.99790 | 0.99913 | 0.00006 | 0.00411 | 1 | 49 | 0.99790 |
| Tuned Random Forest (42f) *(selected)* | 0.99872 | 1.00000 | 0.99698 | 0.99849 | 0.99924 | 0.00000 | 0.00302 | 0 | 36 | 0.99849 |
| Tuned HistGB A (42f, d10) | 0.99865 | 0.99966 | 0.99715 | 0.99840 | 0.99922 | 0.00025 | 0.00285 | 4 | 34 | 0.99841 |
| Tuned HistGB B (42f, d12) | 0.99868 | 0.99975 | 0.99715 | 0.99845 | 0.99924 | 0.00019 | 0.00285 | 3 | 34 | 0.99845 |

---

## 4. Final Locked Held-Out Test Comparison (Day 4 vs Day 5)

| Metric | Day 4 Baseline (`HistGB`, 32f) | Day 5 Selected (`Tuned Random Forest (42f)`) | Change |
| :--- | ---: | ---: | ---: |
| Accuracy | `0.99671` | `0.99814` | `+0.00143` |
| Precision | `0.99773` | `0.99985` | `+0.00212` |
| Recall (Phishing) | `0.99451` | `0.99577` | `+0.00126` |
| F1-Score | `0.99612` | `0.99781` | `+0.00169` |
| ROC-AUC | `0.99899` | `0.99904` | `+0.00005` |
| False Positives (`FP`) | `45` | `3` | `-42` |
| False Negatives (`FN`) | `109` | `84` | `-25` |
| False Positive Rate | `0.00167` | `0.00011` | `-0.00156` |
| False Negative Rate | `0.00549` | `0.00423` | `-0.00126` |
| True Negatives / True Positives | `26,925` / `19,757` | `26,967` / `19,782` | — |

---

## 5. Top 15 Feature Importances (Permutation Importance on Validation Sample)

| Feature | Mean F1 Drop | Std |
| :--- | ---: | ---: |
| `scheme` | `0.25061` | `0.00338` |
| `path_length` | `0.14594` | `0.00116` |
| `has_www_prefix` | `0.14409` | `0.00228` |
| `digit_count` | `0.00020` | `0.00000` |
| `domain_digit_count` | `0.00020` | `0.00000` |
| `uses_https` | `0.00020` | `0.00016` |
| `domain_entropy` | `0.00013` | `0.00009` |
| `path_segment_count` | `0.00007` | `0.00009` |
| `has_suspicious_tld` | `0.00007` | `0.00009` |
| `is_parseable` | `0.00000` | `0.00000` |
| `url_length` | `0.00000` | `0.00000` |
| `domain_length` | `0.00000` | `0.00000` |
| `subdomain_count` | `0.00000` | `0.00000` |
| `dot_count` | `0.00000` | `0.00000` |
| `hyphen_count` | `0.00000` | `0.00000` |

---

## 6. Realistic Out-of-Distribution (OOD) Sanity Check

| URL | Description | Prediction | `p(phishing)` |
| :--- | :--- | :--- | ---: |
| `https://www.example.org` | Root benign | **Benign** | `0.0025` |
| `https://www.example.org/research/paper` | Deep-path benign | **Phishing** | `0.9506` |
| `https://karunya.edu.in/research` | Institutional deep-path benign | **Phishing** | `0.9820` |
| `https://www.st-margaretmarys.manchester.sch.uk` | Multi-part .sch.uk benign | **Benign** | `0.2572` |
| `https://bit.ly/3example` | URL shortener | **Phishing** | `1.0000` |
| `http://paypal.secure-verify.example.xyz/login/update` | Brand impersonation phishing | **Phishing** | `1.0000` |
| `http://192.0.2.45:8080/portal/login` | IP + port phishing | **Phishing** | `1.0000` |

*Note:* Even with improved lexical features, **PhiUSIIL's single-dataset root-homepage bias persists** on normal deep-linked websites (`/research/paper`, `/research`). Adding a second diverse dataset containing legitimate deep-path URLs remains the top recommended data improvement.

---

## 7. Visualizations

- `reports/day5_confusion_matrix.png`
- `reports/day5_model_comparison.png`
- `reports/day5_feature_importance.png`

---

## 8. Limitations

- **Single-dataset bias remains:** PhiUSIIL benign URLs are overwhelmingly root homepages (`path_segment_count == 0`).
- **Offline lexical features only:** No live destination HTML, TLS/WHOIS, redirect chain resolution, or OCR surrounding-context extraction.
- **Not a guarantee of safety:** ML probabilities are baseline estimates, not guaranteed real-world phishing probabilities.
- **QCRCL novelty deferred:** Context-Route Consistency Learning and mismatch-based training are not implemented yet.
