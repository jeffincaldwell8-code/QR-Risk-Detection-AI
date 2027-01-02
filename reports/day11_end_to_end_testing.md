# Day 11 Report — End-to-End Security Validation & QCRCL Evaluation

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Evaluation Date:** `2027-01-02`
> **Data Provenance:** **Controlled Synthetic & Manual Test Cases Only** (RFC 2606 domains `.example`, `.example.org`, `.example.edu` and RFC 5737 documentation IP `192.0.2.10`). **No live phishing websites were contacted.**

---

## 1. Testing Methodology

End-to-end validation was implemented in:
- `tests/test_end_to_end.py` — Exercises the full 10-stage Flask pipeline (`POST /api/scan`, `POST /scan`, `POST /api/report/{json,pdf}`) plus failure injection and security controls.
- `modules/qcrcl_evaluator.py` — Evaluates the QCRCL consistency module independently from the URL-only baseline and categorizes each scenario into diagnostic comparison buckets.
- `scripts/run_day11_evaluation.py` — Generates `reports/day11_validation_summary.json` and real confusion-matrix / robustness plots.

### Pipeline Stages Verified (10/10)
1. Upload & Image Validation
2. QR Code Decoding (`OpenCV QRCodeDetector`)
3. URL Feature Extraction (`42` offline features)
4. Rule-Based URL Analysis (`0–100` provisional)
5. Baseline ML Classifier (`Tuned Random Forest (42f)`)
6. Domain Intelligence (offline hostname analysis)
7. Redirect Analysis (opt-in, SSRF-guarded)
8. Website Content Analysis (opt-in, HTML-only)
9. QCRCL Context-Route Consistency (rule + experimental ML)
10. Explainable Risk Synthesis (`risk_explainer.py`) & Per-Scan Execution Status

---

## 2. Controlled 12-Scenario QR Security Test Collection

| Scenario ID | Label | Type | Rule Consistency | Score | ML Consistency | URL Rule Score | URL ML | Bucket |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | :--- | :--- |
| `S01_NORMAL_HTTPS` | Normal HTTPS website | `synthetic` | Likely Context-Route Match | `100` | Consistent (Match) | `0` | Benign | `neither_flagged` |
| `S02_SUSPICIOUS_URL_IP` | Suspicious IP-based URL | `synthetic` | Potential Context-Route Mismatch | `15` | Inconsistent (Mismatch) | `54` | Phishing | `both_concerning` |
| `S03_URL_SHORTENER` | URL shortening service | `synthetic` | Insufficient Evidence | `None` | Insufficient Evidence | `15` | Phishing | `insufficient_evidence` |
| `S04_MISLEADING_DESTINATION` | Brand-impersonating host | `synthetic` | Potential Context-Route Mismatch | `24` | Inconsistent (Mismatch) | `60` | Phishing | `both_concerning` |
| `S05_UNUSUAL_URL_PARAMS` | Unusual params & encoding | `synthetic` | Likely Context-Route Match | `100` | Consistent (Match) | `40` | Phishing | `url_only_flagged` |
| `S06_LEGIT_CTX_SUSP_DEST` | Legit context + banking dest | `synthetic` | Potential Context-Route Mismatch | `15` | Inconsistent (Mismatch) | `0` | Phishing | `both_concerning` |
| `S07_MATCHING_CTX_DEST` | Matching shopping + checkout | `synthetic` | Likely Context-Route Match | `71` | Consistent (Match) | `0` | Phishing | `url_only_flagged` |
| `S08_INSUFFICIENT_CONTEXT` | Missing context | `manual_test_case` | Context Unavailable | `None` | Insufficient Evidence | `0` | Benign | `insufficient_evidence` |
| `S09_MATCHING_EVENT_REG` | Matching event registration | `manual_test_case` | Likely Context-Route Match | `90` | Consistent (Match) | `0` | Phishing | `url_only_flagged` |
| `S10_NON_URL_TEXT` | Non-URL plain text QR | `manual_test_case` | Insufficient Evidence | `None` | Insufficient Evidence | `None` | N/A | `insufficient_evidence` |
| `S11_MATCHING_EDU_LOGIN` | Education + LMS login | `synthetic` | Partial / Review Recommended | `55` | Consistent (Match) | `8` | Phishing | `both_concerning` |
| `S12_CONTEXT_PAYMENT_MISMATCH` | Healthcare → shopping checkout | `synthetic` | Potential Context-Route Mismatch | `36` | Inconsistent (Mismatch) | `0` | Phishing | `both_concerning` |

*(Unreadable/blank QR image scenario is tested directly via HTTP `422` in `tests/test_end_to_end.py`.)*

---

## 3. QCRCL Reliability Evaluation Metrics (Actual Run)

### 3.1 Controlled 12-Scenario Collection (`9` synthetic, `3` manual)
- **Context Extraction Success Rate:** `1.0000` (`100.0%` on manual-context inputs; OCR unavailable without native Tesseract)
- **Context Purpose Classification Accuracy:** `0.9091` (`10/11`; `S10` expected `General information`, predicted `Unknown purpose`)
- **Destination Purpose Classification Accuracy:** `0.7500` (`9/12`; `S08` predicted `Unknown`, `S11` predicted `Login or authentication`, `S12` predicted `Payment` instead of `Shopping`)
- **Insufficient-Evidence Handling Rate:** **`1.0000` (`3/3`)** — correctly abstained on `S03`, `S08`, and `S10`
- **Day 8 Rule-Based Consistency (`n=9` scorable):** `Acc=0.8889`, `Match P=1.0000 / R=0.8000 / F1=0.8889`, `Mismatch P=0.8000 / R=1.0000 / F1=0.8889`, `CM=[[4, 0], [1, 4]]` (`S11` scored `55`, classified as `Partial / Review Recommended`)
- **Day 9 Experimental ML Consistency (`n=9` scorable):** `Acc=1.0000`, `CM=[[4, 0], [0, 5]]` *(reflects controlled synthetic template separability — NOT real-world accuracy)*

### 3.2 Locked Day 9 Synthetic Test Split (`qcrcl_test.csv`, `n=58`)
- **Day 8 Rule-Based:** `Acc=0.8966`, `Prec=1.0000`, `Rec=0.8286`, `F1=0.9062`, `CM=[[23, 0], [6, 29]]`
- **Day 9 ML Model (`Decision Tree`):** `Acc=1.0000`, `Prec=1.0000`, `Rec=1.0000`, `F1=1.0000`, `CM=[[23, 0], [0, 35]]`

![QCRCL Confusion Matrices](day11_qcrcl_confusion_matrix.png)

### 3.3 Baseline Comparison Buckets (`n=12`)
- `url_only_flagged`: `3` (`S05`, `S07`, `S09`) — notably, `S07` and `S09` had rule score `0` (clean URLs) but were flagged by the Day 5 URL ML model due to PhiUSIIL path-length bias.
- `context_mismatch_only`: `0` (note: `S06` and `S12` both had **URL rule score `0`**, meaning **QCRCL caught the mismatch purely from context vs destination**, even though the biased URL ML model also fired!)
- `both_concerning`: `5` (`S02`, `S04`, `S06`, `S11`, `S12`)
- `insufficient_evidence`: `3` (`S03`, `S08`, `S10`)
- `neither_flagged`: `1` (`S01`)

---

## 4. Failure-Handling Verification

Verified in `tests/test_end_to_end.py`:
- Missing QR code / unreadable blank image → HTTP `422` clean error, file deleted.
- Missing URL ML model file → `available=False`, `predicted_label="Unavailable"`.
- Unexpected ML output (class label `9`, `NaN` probability) → caught and returned as `Inference Error`.
- Missing QCRCL model file & out-of-range probability (`1.5, -0.5`) → caught and returned as `Unavailable` / `Inference Error`.
- Network timeout (mocked) on redirect and website analyzers → `"Analysis timed out"` / `"Website content analysis unavailable."` (never classified as malicious).
- Injected runtime exception in ML predictor during `/api/scan` → remaining independent checks complete normally and missing evidence is surfaced in `missing_or_inconclusive`.

---

## 5. Limitations & Future Work

1. All QCRCL evaluation metrics above are measured on **synthetic or manually constructed test cases**, not real-world paired QR-poster/website phishing campaigns.
2. Native **Tesseract OCR** binary is not installed in this Windows environment; poster OCR gracefully degrades to manual context input.
3. The Day 5 PhiUSIIL URL ML model shows **path-length / `www.` structural bias**, causing deep-linked benign URLs (`S07`, `S09`) to be falsely flagged by the URL ML model while QCRCL correctly recognizes context-destination alignment.
4. A context-route mismatch is a **suspicious indicator requiring review**, never automatic proof of phishing.
