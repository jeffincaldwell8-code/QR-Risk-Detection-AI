# Day 8 Report — QCRCL Context-Route Consistency Analysis Foundation

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Status:** Day 8 foundation complete (rule-based consistency baseline — **not yet trained with mismatch-based learning or scientifically validated**).

---

## 1. Objective

Begin implementing the core proposed novelty of **QCRCL**: checking whether a QR code's **surrounding context**, **advertised purpose**, and **actual destination behavior** are consistent — kept strictly **separate** from the Day 4/5 ML phishing classifier.

---

## 2. Modules Implemented

1. **`modules/qr_context_extractor.py`**
   - Attempts OCR text extraction via `pytesseract` (checks `PATH` and standard Windows install locations).
   - **Environment note:** `pytesseract` Python package is installed; native `tesseract.exe` binary is **not** currently installed on this system, so OCR degrades gracefully without breaking QR decoding.
   - Supports optional user-supplied `manual_context` (explicitly tagged `context_source="manual_input"`, never fabricated).
   - Extracts `purpose_keywords`, `keyword_groups`, `context_entities`, `context_type`, `context_available`, `ocr_confidence`, and `extraction_status`.

2. **`modules/context_purpose_analyzer.py`**
   - Explainable weighted keyword/phrase classifier across 11 categories: *Event information*, *Event registration*, *Education*, *Banking*, *Payment*, *Shopping*, *Login or authentication*, *Social media*, *Healthcare*, *General information*, *Unknown purpose*.
   - Reports `match_strength` (`strong` / `moderate` / `weak` / `none`) and explicitly states it is **not** a calibrated probability.

3. **`modules/destination_purpose_analyzer.py`**
   - Infers apparent destination purpose strictly from existing Day 6/7 evidence (HTML title, meta description, login/payment cues, forms, password fields, URL path hints).
   - Never assumes domain name alone proves purpose; returns `Unknown purpose` (`insufficient_evidence`) when website content is unavailable and path cues are absent.

4. **`modules/context_route_consistency.py`**
   - **Unambiguous score direction:** `0–100` where **`100` = Strong Consistency (Match)**, **`0` = Strong Inconsistency (Mismatch)**, and **`None` = Insufficient Evidence**.
   - **Configurable weights (`DEFAULT_WEIGHTS`, sum = `100`):**
     - `purpose_alignment`: `40`
     - `action_behavior_alignment`: `25`
     - `keyword_overlap`: `20`
     - `content_presence`: `15`
   - Includes a `COMPATIBLE_PAIRS` matrix (so e.g. *Education ↔ Login* for campus portals or *Event information ↔ Registration* are **not** falsely flagged as mismatches).
   - Clearly states: *"A mismatch score is a suspicious indicator requiring review — NOT automatic proof of phishing."*

5. **`modules/qcrcl_explanation.py`**
   - Converts real extracted context, purpose, behavior, and consistency outputs into concise, grounded plain-language explanations.

---

## 3. Verification (`tests/test_day8_qcrcl.py`)

Covers mocked OCR extraction, empty/error OCR degradation, manual context tagging, all major context purpose categories, event-schedule match, event-registration vs banking-login mismatch, education + campus login compatibility, inaccessible destination (`Insufficient Evidence`), missing context (`Context Unavailable`), custom configurable weights, and Flask HTML/JSON integration verifying strict separation from the Day 4/5 ML model.

*(Verified across the entire repository test suite — **98/98 tests passing** across Days 1–8.)*

---

## 4. Known Limitations

- Native **Tesseract OCR binary (`tesseract.exe`)** is not installed locally yet; until installed, automatic image OCR reports unavailable and users can supply poster text manually.
- Rule-based baseline only — **mismatch sample generation** and **trained consistency learning** are planned for subsequent phases.
- No accuracy or benchmark claim is made for the QCRCL consistency baseline prior to real poster-destination dataset evaluation.
