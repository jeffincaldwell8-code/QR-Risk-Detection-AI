# QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI

> **Phase Status:** **Day 3 — Dataset Collection, Preparation & ML Pipeline Foundation**
> Real public dataset prepared (`234,180` unique URLs). **No ML model trained yet** (training starts on Day 4).

---

## Project Overview

Malicious QR codes can redirect users to phishing websites, fraudulent payment pages, fake login portals, and impersonated services.

The long-term goal of **QCRCL** (deadline: **January 4, 2027**) is to detect QR code risks by learning the consistency between a QR code's **surrounding visual/text context** and its **actual destination route**, with explainable scoring.

### Completed Phases

- **Day 1 — Foundation:** Flask web app, secure QR image upload, OpenCV QR decoding, offline content validation, dark cybersecurity UI, and 20 baseline tests.
- **Day 2 — URL Feature Extraction & Preliminary Analysis:** Offline URL feature extractor (`modules/url_feature_extractor.py` with `tldextract` PSL + brand impersonation heuristics), provisional 0–100 rule-based analyzer (`modules/url_analyzer.py`), dashboard visualizations, and 15 Day 2 tests.
- **Day 3 — Dataset Collection, Preparation & ML Pipeline Foundation:**
  - Verified public dataset downloaded (**PhiUSIIL Phishing URL Dataset**, UCI ID `967`, CC BY 4.0)
  - Reusable preprocessing pipeline (`modules/dataset_preprocessor.py`) reusing Day 2's feature extractor
  - Real statistical analysis & 5 Matplotlib/Seaborn plots (`modules/dataset_analysis.py`, `reports/dataset_report.md`)
  - Reproducible stratified 80/20 train-test split with zero duplicate URL overlap and train-only `StandardScaler` fit
  - Live dataset readiness card on the Flask dashboard reading from `data/processed/dataset_summary.json`

---

## Dataset Source, License & Labels

- **Name:** PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, Dataset ID `967`)
- **Webpage:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Direct Download:** https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Citation:** Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security.
- **Original Raw Labels:** `1 = Legitimate`, `0 = Phishing`
- **Project Standard Labels (after explicit remapping):** `0 = Benign`, `1 = Phishing`

> Raw downloaded files in `data/raw/` are kept untouched and never overwritten.

---

## Actual Dataset Statistics (Day 3 Run)

| Metric | Value |
| :--- | ---: |
| Raw rows loaded | `235,795` (`56` columns) |
| Missing URL / label rows removed | `0` / `0` |
| Invalid label / invalid URL rows removed | `0` / `0` |
| Conflicting-label URLs removed | `2` |
| Duplicate URL rows removed | `1,613` |
| **Cleaned unique URLs** | **`234,180`** |
| **Benign (`0`)** | **`134,849` (`57.58%`)** |
| **Phishing (`1`)** | **`99,331` (`42.42%`)** |
| Imbalance ratio (majority : minority) | `1.36 : 1` |
| Extracted features | **`32`** (`30` numeric/binary + `2` categorical) |
| Train split (80%, stratified, seed `42`) | **`187,344`** (`107,879` benign, `79,465` phishing) |
| Test split (20%, stratified, seed `42`) | **`46,836`** (`26,970` benign, `19,866` phishing) |
| Train/Test duplicate URL overlap | **`0`** |

Full breakdown, feature statistics, correlations, and plots are saved in [reports/dataset_report.md](reports/dataset_report.md) and `reports/plots/`.

---

## Folder Structure

```text
qr_risk_detection/
├── app.py                        # Flask app (Day 1–3)
├── requirements.txt
├── README.md
├── .gitignore
├── modules/
│   ├── qr_decoder.py             # Day 1: OpenCV QR decoder (optional pyzbar fallback)
│   ├── url_validator.py          # Day 1: Offline content classifier & syntax validator
│   ├── risk_analyzer.py          # Day 1: Baseline placeholder checks
│   ├── url_feature_extractor.py  # Day 2: Offline URL & domain feature extractor
│   ├── url_analyzer.py           # Day 2: Provisional 0–100 rule-based risk scorer
│   ├── dataset_preprocessor.py   # Day 3: Cleaning, dedupe, feature extraction & split
│   └── dataset_analysis.py       # Day 3: Real stats, plots & Markdown report generator
├── scripts/
│   ├── prepare_dataset.py        # CLI: raw CSV -> cleaned -> features -> train/test split
│   └── analyze_dataset.py        # CLI: processed CSV -> reports/plots/*.png + report.md
├── data/
│   ├── raw/                      # Original downloaded dataset (gitignored)
│   ├── processed/                # cleaned_urls.csv, featured_urls.csv, dataset_summary.json
│   ├── train/                    # train_features.csv (80% stratified)
│   └── test/                     # test_features.csv (20% stratified)
├── reports/
│   ├── dataset_report.md
│   ├── day3_progress.md
│   └── plots/                    # 5 generated PNG visualizations
├── templates/                    # index.html, result.html
├── static/                       # css/style.css, js/script.js, images/
├── uploads/                      # Temporary uploaded QR images (gitignored)
└── tests/
    ├── test_day1.py              # 20 Day 1 tests
    ├── test_day2.py              # 15 Day 2 tests
    └── test_dataset_preprocessing.py  # 8 Day 3 tests
```

---

## Setup & Installation (Windows PowerShell)

```powershell
cd "c:\Users\caldw\OneDrive\Desktop\Mini Project\qr_risk_detection"
py -m pip install -r requirements.txt
```

### Reproducing the Day 3 Dataset Pipeline

1. Download the PhiUSIIL zip from UCI into `data/raw/` and extract `PhiUSIIL_Phishing_URL_Dataset.csv` (already present locally if you are using this workspace).
2. Run preprocessing & train/test split:
   ```powershell
   py scripts/prepare_dataset.py
   ```
   *(Optional: pass `--max-samples 40000 --seed 42` for a smaller stratified sample.)*
3. Generate visualizations & Markdown analysis report:
   ```powershell
   py scripts/analyze_dataset.py
   ```

---

## Running the App & Tests

Start the web application:
```powershell
py app.py
```
Open `http://127.0.0.1:5000`.

Run all 43 automated tests:
```powershell
py -m unittest discover -s tests -v
```

---

## Current Capabilities & Limitations

**Capabilities:**
- QR image upload, OpenCV decoding, offline URL/UPI/Wi-Fi/unsafe-scheme classification
- 32 offline lexical/domain features (`tldextract` PSL + brand impersonation heuristics)
- Provisional 0–100 rule-based risk score with explanations and uncertainty notes
- Clean, reproducible 234,180-URL ML dataset split with zero leakage and train-only scaler params

**Limitations:**
- **No trained ML model yet** (scheduled for Day 4).
- **Single-source snapshot:** PhiUSIIL (2023/2024) contains general web URLs rather than real-world mobile QR lures, and `uses_https` has a strong correlation (`-0.6172`) with class labels — Day 4 evaluation must check for HTTPS-shortcut overfitting.
- **Strictly offline:** No live webpage content, SSL/TLS inspection, redirect expansion, or OCR context extraction yet.
- **QCRCL novelty not implemented yet:** Context-Route Consistency Learning and mismatch-based training are reserved for later phases.
