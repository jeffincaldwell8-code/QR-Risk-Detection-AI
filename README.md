# QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI

> **Phase Status:** **Day 4 — Baseline ML Model Training, Evaluation & Flask Integration**
> Baseline classifier trained (`HistGradientBoosting`), saved (`models/phishing_url_model.pkl`, `0.217 MB`), and integrated into Flask. **This is NOT the final QCRCL research novelty** and is **not** a guarantee of website safety.

---

## Project Overview

Malicious QR codes can redirect users to phishing websites, fraudulent payment pages, fake login portals, and impersonated services.

The long-term goal of **QCRCL** (deadline: **January 4, 2027**) is to detect QR code risks by learning the consistency between a QR code's **surrounding visual/text context** and its **actual destination route**, with explainable scoring.

### Completed Phases

- **Day 1 — Foundation:** Flask web app, secure QR image upload, OpenCV QR decoding, offline content validation, dark cybersecurity UI.
- **Day 2 — URL Feature Extraction & Preliminary Analysis:** 32 offline URL/domain features (`tldextract` PSL + brand impersonation heuristics) and provisional 0–100 rule-based analyzer.
- **Day 3 — Dataset Preparation:** PhiUSIIL (UCI ID `967`, CC BY 4.0) cleaned to **234,180** unique URLs (`134,849` Benign, `99,331` Phishing), split 80/20 stratified (`187,344` train / `46,836` test, `0` duplicate overlap), 5 EDA plots and report.
- **Day 4 — Baseline ML Training, Evaluation & Integration:**
  - Compared 3 leak-free `scikit-learn` `Pipeline` classifiers (`Logistic Regression`, `Random Forest`, `HistGradientBoosting`) in `modules/ml_trainer.py`
  - Evaluated with Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, FPR, FNR, training time, and inference latency
  - Added HTTPS/scheme ablation check + out-of-distribution (OOD) deep-path sanity checks
  - Saved `models/phishing_url_model.pkl` (`0.217 MB`) and `models/model_metadata.json`
  - Integrated cached predictor (`modules/ml_predictor.py`) into Flask alongside rule-based analysis, clearly separating **1. ML Prediction**, **2. Rule-Based Analysis**, and **Overall Preliminary Security Assessment**

---

## Dataset Summary (PhiUSIIL — UCI ID 967)

- **Source:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **License:** CC BY 4.0
- **Raw Labels:** `1 = Legitimate`, `0 = Phishing` → **Remapped to Project Standard:** `0 = Benign`, `1 = Phishing`
- **Cleaned Unique URLs:** `234,180` (`134,849` Benign / `99,331` Phishing)
- **Split:** `187,344` Train / `46,836` Test (80/20 stratified, `seed=42`, `0` canonical URL overlap)

---

## Day 4 Baseline ML Results (Held-Out Test Set: 46,836 URLs)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Infer (ms/1k) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `0.9958` | `0.9993` | `0.9908` | `0.9950` | `0.9983` | `0.9986` | `0.0005` | `0.0092` | `2.16` | `1.64` |
| Random Forest | `0.9948` | `0.9987` | `0.9889` | `0.9938` | `0.9986` | `0.9989` | `0.0010` | `0.0111` | `12.31` | `3.50` |
| **HistGradientBoosting** *(selected)* | **`0.9967`** | **`0.9977`** | **`0.9945`** | **`0.9961`** | **`0.9990`** | **`0.9991`** | **`0.0017`** | **`0.0055`** | **`3.44`** | **`2.90`** |

- **Selection Rationale:** Highest multi-criteria score (`0.40*F1 + 0.30*Recall + 0.20*Precision + 0.10*(1-FPR) = 0.9962`), highest phishing recall (`99.45%`), compact saved pipeline (`0.217 MB`), fast inference (`2.90 ms / 1,000 URLs`).
- **Confusion Matrix (`HistGradientBoosting`):** `TN = 26,925`, `FP = 45`, `FN = 109`, `TP = 19,757`.
- **HTTPS/Scheme Ablation:** Dropping `uses_https` and `scheme` lowered accuracy from `0.9967` to `0.9938` and recall from `0.9945` to `0.9913`.

> **Important Real-World Limitation Discovered:** In PhiUSIIL, almost all benign URLs are bare root homepages (`https://www.domain.com` with 0 path segments). As a result, the Day 4 baseline scores `0.9967` in-distribution but **falsely flags legitimate deep-linked URLs** (such as `https://www.example.org/research/paper` or `https://karunya.edu.in/research`) as phishing! See [reports/model_evaluation.md](reports/model_evaluation.md) for full details.

---

## Folder Structure

```text
qr_risk_detection/
├── app.py                        # Flask app (Day 1–4 integrated pipeline)
├── requirements.txt
├── README.md
├── .gitignore
├── modules/
│   ├── qr_decoder.py             # Day 1: OpenCV QR decoder (optional pyzbar fallback)
│   ├── url_validator.py          # Day 1: Offline content classifier & syntax validator
│   ├── risk_analyzer.py          # Day 1: Baseline placeholder checks
│   ├── url_feature_extractor.py  # Day 2: 32 offline URL & domain features (tldextract)
│   ├── url_analyzer.py           # Day 2: Provisional 0–100 rule-based risk scorer
│   ├── dataset_preprocessor.py   # Day 3: Cleaning, dedupe, feature extraction & split
│   ├── dataset_analysis.py       # Day 3: Real stats, plots & Markdown report
│   ├── ml_trainer.py             # Day 4: Pipeline training, comparison & evaluation
│   └── ml_predictor.py           # Day 4: Cached inference wrapper for Flask
├── scripts/
│   ├── prepare_dataset.py        # Day 3 CLI: raw -> cleaned -> features -> train/test
│   ├── analyze_dataset.py        # Day 3 CLI: EDA plots & dataset_report.md
│   └── train_model.py            # Day 4 CLI: train, evaluate, ablate & save model
├── models/
│   ├── phishing_url_model.pkl    # Saved HistGradientBoosting pipeline (0.217 MB)
│   └── model_metadata.json       # Exact feature order, label map, metrics & rationale
├── data/                         # raw/, processed/, train/, test/ (CSVs gitignored)
├── reports/
│   ├── dataset_report.md         # Day 3 report + reports/plots/*.png
│   ├── model_evaluation.md       # Day 4 evaluation report
│   ├── confusion_matrix.png
│   └── model_comparison.png
├── templates/                    # index.html, result.html
├── static/                       # css/style.css, js/script.js, images/
├── uploads/                      # Temporary uploaded QR images (gitignored)
└── tests/
    ├── test_day1.py              # 20 tests
    ├── test_day2.py              # 15 tests
    ├── test_dataset_preprocessing.py  # 8 tests
    └── test_day4_ml.py           # 10 tests
```

---

## Setup, Training & Running (Windows PowerShell)

```powershell
cd "c:\Users\caldw\OneDrive\Desktop\Mini Project\qr_risk_detection"
py -m pip install -r requirements.txt
```

1. **Train & evaluate models (recreates `models/` and `reports/model_evaluation.md`):**
   ```powershell
   py scripts/train_model.py
   ```
2. **Start the Flask web app:**
   ```powershell
   py app.py
   ```
   Open `http://127.0.0.1:5000`.
3. **Run all 53 automated tests:**
   ```powershell
   py -m unittest discover -s tests -v
   ```

---

## Known Limitations

- **Not production-ready:** Single-dataset academic baseline classifier.
- **Root-homepage & HTTPS bias:** PhiUSIIL causes false positives on legitimate deep-linked URLs (`/path/page`). Multi-source dataset balancing (including benign deep-path URLs) is recommended for Day 5.
- **Offline lexical features only:** No live HTML inspection, redirect chain expansion, TLS/WHOIS checks, or OCR visual context extraction yet.
- **Uncalibrated probability:** `predict_proba` outputs are baseline scores, not Platt/isotonic-calibrated confidence guarantees.
- **QCRCL novelty not implemented yet:** Context-Route Consistency Learning and mismatch-based training remain reserved for later phases.
