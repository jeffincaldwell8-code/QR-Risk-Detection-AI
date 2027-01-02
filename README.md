# QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI

> **Phase Status:** **Day 11 — End-to-End Security Validation and Adversarial QR Robustness**
> Active phishing baseline: **`Tuned Random Forest (42f)`** (`models/phishing_url_model.pkl`, `2.647 MB`).
> Separate QCRCL consistency model: **`Decision Tree` (experimental — controlled synthetic data)** (`models/qcrcl_consistency_model.pkl`, `2.8 KB`).
> Automated analysis cannot detect every malicious QR code or guarantee website safety.

---

## Project Overview

Malicious QR codes can redirect users to phishing websites, fraudulent payment pages, fake login portals, and impersonated services.

The long-term goal of **QCRCL** (deadline: **January 4, 2027**) is to detect QR code risks by learning the consistency between a QR code's **surrounding visual/text context** and its **actual destination route**, with explainable scoring.

### Completed Phases

- **Day 1 — Foundation:** Flask web app, secure QR image upload, OpenCV QR decoding, offline content validation, dark cybersecurity UI.
- **Day 2 — URL Feature Extraction & Preliminary Analysis:** 32 offline URL/domain features (`tldextract` PSL + brand impersonation heuristics) and provisional 0–100 rule-based analyzer.
- **Day 3 — Dataset Preparation:** PhiUSIIL (UCI ID `967`, CC BY 4.0) cleaned to **234,180** unique URLs (`134,849` Benign, `99,331` Phishing), split 80/20 stratified (`187,344` train / `46,836` test, `0` duplicate overlap).
- **Day 4 — Baseline ML Training & Integration:** Trained/compared Logistic Regression, Random Forest, and HistGradientBoosting on 32 features; selected `HistGradientBoosting` (`Acc=0.99671`, `F1=0.99612`, `FP=45`, `FN=109`).
- **Day 5 — Error Analysis, Feature Quality & Tuning:**
  - Inspected all 154 Day 4 test errors (`45` FP, `109` FN) in [reports/day5_error_analysis.md](reports/day5_error_analysis.md)
  - Added **10 non-duplicate offline features** (`42` total) in `modules/url_feature_extractor.py`
  - Used a strict **Train (`159,242`) → Validation (`28,102`) → Locked Test (`46,836`)** split (zero test peeking during selection)
  - Compared 5 candidates on Validation and evaluated the winner **once** on the locked Test set
  - Generated confusion matrix, validation comparison, and **permutation feature importance** charts
  - Added plain-language **"Simple Explanation of This Result"** + extended Day 5 feature signals to the Flask result page
- **Day 6 — Domain Intelligence & Safe Redirect Analysis:**
  - Offline domain/hostname intelligence module (`modules/domain_intelligence.py`) reusing `url_feature_extractor.py` (zero paid APIs, no double-counting)
  - Opt-in SSRF-hardened redirect analyzer (`modules/redirect_analyzer.py`): HTTP/HTTPS only, `4s` timeout, max `5` hops, `16 KB` body cap, blocks localhost/private/link-local/cloud metadata IPs and IPv4-mapped IPv6 on every hop, detects hostname changes, shortener redirects, loops, and **HTTPS-to-HTTP downgrades**
  - Integrated **Domain Intelligence & Redirect Analysis** dashboard panel and opt-in checkbox (`name="check_redirects"`, default off so offline scans stay instant)
  - Report: [reports/day6_domain_redirect_analysis.md](reports/day6_domain_redirect_analysis.md)
- **Day 7 — Website Content Analysis & Explainable Risk Assessment:**
  - Opt-in safe HTML analyzer (`modules/website_content_analyzer.py`, BeautifulSoup) with SSRF/hop revalidation, `5s` timeout, `256 KB` cap, HTML-only MIME validation, no JS execution, no form submission
  - Deduplicated explainable risk engine (`modules/risk_explanation.py`) combining ML, rules, domain intel, redirects, and website content without double-counting
  - Added **Website Content Analysis** & **Evidence-Based Risk Explanations** dashboard sections with credential-safety warning
  - Report: [reports/day7_website_content_analysis.md](reports/day7_website_content_analysis.md)
- **Day 8 — QCRCL Context-Route Consistency Analysis Foundation:**
  - Optional OCR / manual QR context extraction (`modules/qr_context_extractor.py`) — degrades gracefully if native Tesseract binary is missing
  - Explainable context purpose classifier (`modules/context_purpose_analyzer.py`) and destination purpose analyzer (`modules/destination_purpose_analyzer.py`)
  - Configurable `0–100` context-route consistency analyzer (`modules/context_route_consistency.py`, `100 = Match`, `0 = Mismatch`, `None = Insufficient Evidence`)
  - Grounded QCRCL explanation builder (`modules/qcrcl_explanation.py`), integrated separately from the Day 4/5 ML model
  - Report: [reports/day8_qcrcl_foundation.md](reports/day8_qcrcl_foundation.md)
- **Day 9 — QCRCL Dataset Development & Experimental Consistency Learning Model:**
  - Controlled synthetic paired dataset (`data/qcrcl_context_route_dataset.csv`, `294` pairs, RFC 2606 domains, `sample_type="synthetic"`, `phishing_label=-1` unverified) with grouped leak-free Train/Val/Test splits (`0` group-family overlap)
  - Label-free QCRCL feature extractor (`modules/qcrcl_feature_extractor.py`, `25` features) and cached inference wrapper (`modules/qcrcl_predictor.py`)
  - Separate experimental ML consistency model (`models/qcrcl_consistency_model.pkl`) leaving the Day 5 phishing model untouched
  - Scripts: `scripts/prepare_qcrcl_dataset.py`, `scripts/train_qcrcl_model.py`, `scripts/evaluate_qcrcl_model.py`
  - Reports: [reports/day9_dataset_statistics.md](reports/day9_dataset_statistics.md), [reports/day9_qcrcl_evaluation.md](reports/day9_qcrcl_evaluation.md), [reports/day9_qcrcl_research_progress.md](reports/day9_qcrcl_research_progress.md)
- **Day 10 — Advanced Explainable QR Risk Intelligence Dashboard:**
  - Unified non-averaging risk intelligence engine (`modules/risk_explainer.py`) synthesizing all 5 module layers with canonical deduplication, positive vs suspicious indicators, missing/inconclusive tracking, influencing QCRCL features, and tailored recommendations
  - Safe downloadable **JSON** and **PDF** report generator (`modules/report_generator.py`, powered by `PyMuPDF`) exposed via `/api/report/json` and `/api/report/pdf`
  - Visual **Context-Route Comparison Flow**, **Risk Evidence Breakdown** bars, and 5-module summary strip on `templates/result.html`
  - Documentation: [reports/day10_explainability_documentation.md](reports/day10_explainability_documentation.md)
- **Day 11 — End-to-End Security Validation & Adversarial QR Robustness:**
  - 10-stage end-to-end tests across 10+ QR scenarios + failure handling (`tests/test_end_to_end.py`)
  - Controlled adversarial QR robustness benchmark across 18 transformations (`tests/test_qr_robustness.py`, `scripts/run_day11_evaluation.py`) — **`48/54` (`88.9%`)** decode rate, **`100%`** risk consistency on decoded payloads
  - Separate QCRCL reliability evaluator & URL-baseline comparator (`modules/qcrcl_evaluator.py`)
  - Targeted security hardening: decompression-bomb protection (`25 MP / 8000 px`), CSP & `Cache-Control: no-store` headers, CRLF/control-char rejection, ML output bounds validation, null-byte/path-containment checks, `512 KB` report cap, and isolated failure handling
  - Dashboard **Per-Scan Module Execution Status** strictly separated from the **Development Validation & Benchmark Summary**
  - Reports & charts: [reports/day11_end_to_end_testing.md](reports/day11_end_to_end_testing.md), [reports/day11_robustness_evaluation.md](reports/day11_robustness_evaluation.md), [reports/day11_security_audit.md](reports/day11_security_audit.md), `reports/day11_robustness_chart.png`, `reports/day11_qcrcl_confusion_matrix.png`

---

## Day 5 Feature Additions (`32 → 42` features)

| New Feature | Purpose |
| :--- | :--- |
| `path_length`, `query_length` | Measures path/query verbosity separately from hostname length |
| `url_entropy` | Shannon entropy of the full URL to catch randomized tokens |
| `domain_digit_ratio`, `url_special_char_ratio` | Length-normalized character composition ratios |
| `has_suspicious_path_or_query` | Flags redirect/auth/executable patterns (`redirect=`, `token=`, `.php`, `.exe`, `.apk`, etc.) |
| `has_suspicious_tld` | Static heuristic for commonly abused low-cost/free TLDs |
| `is_institutional_tld` | Detects `.edu`, `.gov`, `sch.`, `ac.` suffixes (directly targets Day 4 school/city FPs) |
| `max_consonant_run` | Catches random/DGA-like consonant sequences in domain names |
| `has_www_prefix` | Exposes `www.` structural pattern bias for transparent auditing |

---

## Day 5 Evaluation Results (Actual Run)

### Validation Comparison (`28,102` rows — used for tuning & selection)

| Model | Val Prec | Val Rec | Val F1 | Val AUC | FPR | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 4 Baseline (HistGB, 32f) | `0.99765` | `0.99539` | `0.99651` | `0.99922` | `0.00173` | `28` | `55` |
| Logistic Regression (42f) | `0.99992` | `0.99589` | `0.99790` | `0.99913` | `0.00006` | `1` | `49` |
| **Tuned Random Forest (42f)** *(selected)* | **`1.00000`** | **`0.99698`** | **`0.99849`** | **`0.99924`** | **`0.00000`** | **`0`** | **`36`** |
| Tuned HistGB A (42f, d10) | `0.99966` | `0.99715` | `0.99840` | `0.99922` | `0.00025` | `4` | `34` |
| Tuned HistGB B (42f, d12) | `0.99975` | `0.99715` | `0.99845` | `0.99924` | `0.00019` | `3` | `34` |

### Locked Held-Out Test Set Comparison (`46,836` URLs)

| Metric | Day 4 Baseline (`HistGB`, 32f) | Day 5 Selected (`Tuned Random Forest`, 42f) | Change |
| :--- | ---: | ---: | ---: |
| Accuracy | `0.99671` | **`0.99814`** | `+0.00143` |
| Precision | `0.99773` | **`0.99985`** | `+0.00212` |
| Recall (Phishing) | `0.99451` | **`0.99577`** | `+0.00126` |
| F1-Score | `0.99612` | **`0.99781`** | `+0.00169` |
| ROC-AUC | `0.99899` | **`0.99904`** | `+0.00005` |
| False Positives (`FP`) | `45` | **`3`** | **`-42`** |
| False Negatives (`FN`) | `109` | **`84`** | **`-25`** |

- **Top Permutation Importances:** `scheme` (`0.25061`), `path_length` (`0.14594`), `has_www_prefix` (`0.14409`), `digit_count` (`0.00020`), `domain_digit_count` (`0.00020`).
- **Fixed FP Example:** `https://www.st-margaretmarys.manchester.sch.uk` dropped from `p = 0.993` (Day 4 FP) to `p = 0.2572` (Day 5 Benign).
- Full reports & charts: [reports/day5_error_analysis.md](reports/day5_error_analysis.md), [reports/day5_evaluation.md](reports/day5_evaluation.md), `reports/day5_confusion_matrix.png`, `reports/day5_model_comparison.png`, `reports/day5_feature_importance.png`.

---

## Current Limitations (Honest Research Findings)

- **Strong Dataset Bias Confirmed Quantitatively:** Permutation importance proves `scheme`, `path_length`, and `has_www_prefix` drive almost the entire PhiUSIIL F1 score. Real-world legitimate deep-linked URLs (e.g., `https://www.example.org/research/paper`, `https://karunya.edu.in/research`) are still misclassified as phishing (`p = 0.9506`, `0.9820`).
- **Offline Lexical Features Only:** No live destination HTML, TLS/WHOIS, redirect chain expansion, or OCR surrounding-context extraction yet.
- **Not a Guarantee of Safety:** ML probabilities are baseline estimates, not guaranteed real-world phishing probabilities.
- **QCRCL Novelty Not Implemented Yet:** Context-Route Consistency Learning and mismatch-based training remain reserved for upcoming phases.

---

## How to Run & Reproduce (Windows PowerShell)

```powershell
cd "c:\Users\caldw\OneDrive\Desktop\Mini Project\qr_risk_detection"
py -m pip install -r requirements.txt
```

1. **Run Day 4 error analysis:** `py scripts/analyze_errors.py`
2. **Run Day 5 feature extraction, tuning & evaluation:** `py -u scripts/train_day5.py`
3. **Prepare, train & evaluate Day 9 QCRCL consistency model:**
   ```powershell
   py scripts/prepare_qcrcl_dataset.py
   py scripts/train_qcrcl_model.py
   py scripts/evaluate_qcrcl_model.py
   ```
4. **Start Flask web app:** `py app.py` → open `http://127.0.0.1:5000`
5. **Run Day 11 validation benchmark & charts:** `py scripts/run_day11_evaluation.py`
6. **Run all 117 automated tests (Days 1–11):** `py -m unittest discover -s tests -v`
