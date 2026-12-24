# QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI

> **Phase Status:** **Day 2 — URL Feature Extraction & Preliminary Security Analysis**
> No trained AI/ML model is active yet. Risk scores (0–100) use provisional static rules only.

---

## Project Overview

Malicious QR codes can redirect users to phishing websites, fraudulent payment pages, fake login portals, and impersonated services.

The long-term goal of **QCRCL** (deadline: **January 4, 2027**) is to detect QR code risks by learning the consistency between a QR code's **surrounding visual/text context** and its **actual destination route**, with explainable scoring.

### Completed Phases

- **Day 1 — Foundation:** Flask web app, secure QR image upload, OpenCV QR decoding, offline content validation, dark cybersecurity UI, and baseline tests.
- **Day 2 — URL Feature Extraction & Preliminary Analysis:**
  - Offline URL feature extraction module (`modules/url_feature_extractor.py`) using Python stdlib + `tldextract` (bundled Public Suffix List snapshot, zero network access)
  - Rule-based preliminary risk scoring module (`modules/url_analyzer.py`) producing a **0–100** provisional score, risk classification, weighted indicator explanations, and honest uncertainty notes
  - Dashboard integration showing domain hierarchy, basic structural metrics with visual bars, security flags, keyword chips, score meter, and detailed reasons
  - Automated Day 2 unit & integration test suite (`tests/test_day2.py`)

---

## Folder Structure

```text
qr_risk_detection/
│
├── app.py                        # Flask application, routes, upload security & full pipeline
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & setup instructions
├── .gitignore
│
├── modules/
│   ├── __init__.py
│   ├── qr_decoder.py             # OpenCV multi-pass QR decoder (optional pyzbar fallback)
│   ├── url_validator.py          # Offline content classifier & syntax validator (Day 1)
│   ├── risk_analyzer.py          # Day 1 baseline indicator checks (preserved)
│   ├── url_feature_extractor.py  # Day 2 offline URL & domain feature extractor (tldextract)
│   └── url_analyzer.py           # Day 2 provisional 0–100 rule-based risk scorer
│
├── templates/
│   ├── index.html                # Main QR upload dashboard
│   └── result.html               # Preliminary security report with Day 2 visualizations
│
├── static/
│   ├── css/style.css             # Dark navy glassmorphism theme + Day 2 score/feature styles
│   ├── js/script.js              # Drag-and-drop upload, preview, copy & JSON report export
│   └── images/
│
├── uploads/                      # Temporary server-side image storage (gitignored)
│
└── tests/
    ├── __init__.py
    ├── test_day1.py              # 20 Day 1 unit & integration tests
    └── test_day2.py              # 15 Day 2 feature extraction, scoring & integration tests
```

---

## How URL Feature Extraction Works (`modules/url_feature_extractor.py`)

All extraction runs strictly **offline** (no HTTP requests, no DNS lookups, no page downloads).

1. **Basic URL Features:** URL length, domain length, subdomain count, dots in hostname, hyphens in hostname, digits in URL, special characters (non-alphanumeric count), path segment count, query parameter count, and fragment presence (`#`).
2. **Security-Related Features:** HTTPS usage, IPv4/IPv6 literal host detection, `@` symbol detection (distinguishing authority trick vs path/query), suspicious percent-encoding (double encoding `%25XX`, `%00`, `%2F`, `%40`, excessive `%XX`), punycode (`xn--`), complex domain patterns (long hostname/label, `--`, high digit ratio, Shannon entropy), non-standard ports, URL shorteners, double slash (`//`) in path, and sensitive credential/payment keywords.
3. **Domain Features (`tldextract` offline PSL):** Accurately separates `subdomain`, `registered_domain`, and `public_suffix` (handles multi-part suffixes such as `.co.uk`, `.edu.in`, `.gov.in`). Includes basic brand impersonation heuristics (subdomain brand abuse, compound registered domain, homoglyph/leetspeak normalization, and `SequenceMatcher` similarity) while skipping exact official brand domains to reduce false positives.

---

## How the Preliminary Risk Score Is Calculated (`modules/url_analyzer.py`)

The analyzer assigns additive, transparent rule weights capped to **`0–100`**:

| Provisional Range | Classification |
| :--- | :--- |
| `0–29` | Low Risk |
| `30–59` | Moderate Risk |
| `60–79` | High Risk |
| `80–100` | Critical Risk |

*Note:* Individual mild signals (e.g., plain HTTP alone = `+12`, excessive subdomains alone = `+12`, non-standard port alone = `+12`, single keyword like `/login` = `+8`, very long URL alone = `+14`) stay in **Low Risk** so normal unusual URLs are not falsely flagged as malicious. Higher-risk signals (such as `@` in authority = `+28`, raw IP host = `+22`, brand homoglyph/typosquatting = `+32`, punycode = `+20`, unsafe `javascript:`/`data:` scheme = `85`) raise the score accordingly.

> **Important:** These thresholds are **provisional** and have **not** been scientifically validated on a labeled dataset. A **Low Risk** score does **not** guarantee that a URL is safe.

---

## Setup & Installation (Windows PowerShell)

```powershell
cd "c:\Users\caldw\OneDrive\Desktop\Mini Project\qr_risk_detection"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Without a virtual environment:

```powershell
py -m pip install -r requirements.txt
```

*(Note: `pyzbar` is optional and left commented in `requirements.txt` because it requires `libzbar` / Visual C++ Redistributable on Windows. OpenCV works out of the box.)*

---

## Running the Application

```powershell
cd "c:\Users\caldw\OneDrive\Desktop\Mini Project\qr_risk_detection"
py app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

---

## Running All Tests

```powershell
py -m unittest discover -s tests -v
```

---

## API Endpoints

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Main QR scanner dashboard |
| `POST` | `/scan` | Upload QR image (`qr_image`) and render `result.html` |
| `POST` | `/api/scan` | Upload QR image (`qr_image`) and receive JSON (`decode`, `validation`, `risk`, `features`, `analysis`) |
| `GET` | `/uploads/<filename>` | Safely serve generated preview images |
| `GET` | `/health` | Health check (`ai_model_loaded: false`) |

---

## Current Limitations (Day 2)

- **No trained AI/ML model yet:** Scoring relies purely on hand-crafted provisional rules.
- **Strictly offline:** Does not inspect live destination HTML, SSL certificates, DNS records, or domain age.
- **No redirect expansion:** Shortened URLs (e.g., `bit.ly`) cannot be resolved yet.
- **No visual/OCR context analysis:** Cannot yet compare surrounding poster/label text with the destination route (QCRCL novelty).
- **Basic brand list:** Impersonation checks cover a curated static list of major brands only.
- **No database/history:** Scans are not persisted across sessions.

---

## Planned Future Phases (Not Implemented Yet)

- Redirect chain inspection and domain identity/reputation analysis
- Destination website content & behavior inspection
- Trained ML/AI URL phishing classifier
- OCR & surrounding QR visual context extraction
- Artificial mismatch sample generation
- **Context-Route Consistency Learning (QCRCL)** & explainable AI scoring
- Benchmark evaluation and research validation
