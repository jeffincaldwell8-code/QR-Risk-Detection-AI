# Day 10 Documentation — Advanced Explainable QR Risk Intelligence Dashboard

> **Project:** AI-Powered Malicious QR Code Detection and Risk Assessment System (QCRCL)
> **Status:** Day 10 complete — integrates all Day 1–9 modules without rebuilding or replacing trained models.

---

## 1. New Modules

- **`modules/risk_explainer.py`** — Unified, non-averaging explainable risk intelligence engine combining findings from all 5 module layers without double-counting duplicate indicators.
- **`modules/report_generator.py`** — Generates sanitized, downloadable **JSON** and **PDF** security assessment reports (via `PyMuPDF` / `fitz`, already installed — zero new dependencies added).

---

## 2. Architecture & Unified 5-Module Integration

```text
QR Image Upload
  → OpenCV QR Decoding (Day 1)
  → Offline URL Validation & 42 Features (Day 1/2/5)
  → [1] Rule-Based URL Analysis (Day 2)
  → [2] Baseline ML Prediction (Day 4/5 Tuned Random Forest)
  → [3] Domain Intelligence & Opt-in Safe Redirects (Day 6)
  → [4] Opt-in Safe Website HTML Analysis (Day 7)
  → [5] QCRCL Context Extraction, Purpose & Consistency Model (Day 8/9)
  → Day 10 Unified Risk Intelligence Engine (modules/risk_explainer.py)
  → Dashboard UI + Downloadable Sanitized JSON / PDF Report
```

All original module outputs remain independently accessible.

---

## 3. Explainability & Risk Aggregation Methodology

- **No blind averaging:** ML phishing probabilities, rule-based URL scores, and QCRCL consistency scores measure distinct properties and are **never averaged together**.
- **Deduplication:** Equivalent signals reported by multiple modules (e.g., `ip_host`, `non_https`, `url_shortener`, `punycode`, `brand_impersonation`, `https_downgrade`) are merged via canonical keys so they are never double-counted.
- **Bounded evidence-tiered synthesis (`unified_risk_score`, `0–100`, provisional):**
  - Base: Day 2 rule-based URL score (`0–100`).
  - Baseline ML `Phishing` prediction: `+15` bounded caution adjustment.
  - Runtime redirect hazards: HTTPS downgrade `+18`, unsafe target blocked `+15`, excessive hops `+10`.
  - Contextual HTML risks: external form action `+18`, password on suspicious host `+15`, urgent payment wording `+10`.
  - QCRCL consistency mismatch: `+16` when rule and ML agree on mismatch; `+10` for single-signal mismatch (never treated as proof of phishing!).
  - Capped to `[0, 100]` (`0–29` Low, `30–59` Moderate, `60–79` High, `80–100` Critical).
- **Missing / inconclusive transparency:** Skipped opt-in checks, unavailable OCR, failed fetches, or missing models are explicitly listed under `missing_or_inconclusive` rather than assumed safe.
- **QCRCL feature transparency:** Reuses `modules/qcrcl_feature_extractor.py` to display exact feature values driving the consistency outcome (`purpose_pair_type`, `purpose_exact_match`, `purpose_high_conflict`, `keyword_overlap_ratio`, `action_behavior_aligned`, `password_field_present`, `https_downgrade`, etc.).

---

## 4. Dashboard Functionality (`templates/result.html`)

- **Unified Risk Intelligence Summary** with 5 distinct module tiles and transparent score composition chips.
- **Context-Route Comparison Flow:** `QR IMAGE CONTEXT → EXPECTED PURPOSE → ACTUAL DESTINATION → CONSISTENCY RESULT` + influencing QCRCL feature chips.
- **Risk Evidence Breakdown** visual horizontal bars across 5 categories (`URL`, `Domain`, `Redirect`, `Website Content`, `Context Consistency`), distinguishing observed flags, model outputs, and missing checks.
- **Suspicious Indicators vs Positive Safety Indicators** + tailored **Recommended User Actions** + **Missing/Inconclusive Findings**.
- **Downloadable Sanitized Reports:** `POST /api/report/json` and `POST /api/report/pdf` (strips any secrets, server paths, or internal keys).

---

## 5. Verification (`tests/test_day10_dashboard.py`)

Verified with controlled mock test data (explicitly marked as test data) covering:
- Unified non-averaging aggregation & canonical deduplication
- Missing/unavailable module transparency (never assumed safe)
- Sanitized JSON & valid PDF generation via PyMuPDF (confirmed no leaked fields)
- Flask dashboard rendering & `/api/report/{json,pdf}` download endpoints
- Unsupported report format (`400`)

*(Full suite verification recorded after test run — **110/110 tests passing** across Days 1–10.)*

---

## 6. Limitations & Future Improvements

- Unified score weights are **provisional heuristic adjustments** (not calibrated on real-world paired data).
- The system **cannot detect every malicious or compromised QR code**.
- Uncalibrated ML probabilities are model outputs, not guaranteed real-world probabilities.
- A context-route mismatch is a suspicious indicator, not proof of phishing.
- **Future improvements:** real paired QR-poster + destination dataset collection, calibrated multi-modal fusion, semantic embeddings (`sentence-transformers`), and native Tesseract OCR setup.
