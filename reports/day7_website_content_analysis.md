# Day 7 Report — Website Content Analysis & Explainable Risk Assessment

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Status:** Day 7 complete — **QCRCL context-route consistency novelty is NOT implemented yet.**

---

## 1. Objective

Extend the Day 1–6 QR Risk Detection AI system beyond URL and redirect checks by adding:
1. Optional, SSRF-hardened **HTML website content analysis** (`modules/website_content_analyzer.py`) using BeautifulSoup.
2. A deduplicated, evidence-based **explainable risk assessment engine** (`modules/risk_explanation.py`).
3. Dashboard integration with clear warnings that automated analysis cannot guarantee website safety.

---

## 2. Implemented Modules

### `modules/website_content_analyzer.py`
- Parses HTML strictly offline with `BeautifulSoup(..., "html.parser")` after stripping `<script>`, `<style>`, `<noscript>`, and `<svg>` tags.
- Extracts: `website_title`, `meta_description`, `page_text_length`, `total_links`, `external_links`, `external_link_ratio`, `form_count`, `external_form_actions`, `password_fields`, `email_fields`, `hidden_fields`, `iframe_count`, `login_keywords`, `payment_keywords`, `urgent_keywords`, `html_structure_flags`, and context-aware `suspicious_indicators`.
- Reuses Day 6's `validate_safe_target_url()` on the initial URL and **every redirect hop** before connecting.
- **Safety limits:** HTTP/HTTPS only, `5.0s` timeout, `256 KB` max response cap, `text/html` / `application/xhtml+xml` Content-Type validation only, max `5` redirects, loop detection, no JS execution, no form submission, no login, no file downloads.
- Returns exact status **`"Website content analysis unavailable."`** when blocked, unreachable, timed out, oversized, or non-HTML — never classifying an inaccessible site as phishing.
- Never classifies a legitimate site as phishing solely for having a login form, password field, payment wording, external links, or HTTPS.

### `modules/risk_explanation.py`
- Combines real evidence from all 5 sources: ML prediction (Day 4/5), rule-based URL analysis (Day 2), domain intelligence (Day 6), redirect analysis (Day 6), and website content analysis (Day 7).
- Merges duplicate canonical keys (e.g., `ip_host`, `non_https`, `url_shortener`, `punycode`, `brand_impersonation`) so indicators are **never double-counted**.
- Every explanation maps strictly to an actual detected signal.
- Clearly labels uncalibrated ML probabilities as model scores rather than guaranteed real-world probabilities.
- Emits the safety warning: *"Automated analysis cannot guarantee website safety. Do not enter credentials or sensitive information into suspicious websites."*

---

## 3. Verification (`tests/test_day7_website_explanation.py`)

All tests use **mocked HTML and mocked network responses** (zero live requests to phishing sites):
- Title, meta description, links, external links, forms, external form action, password/email/hidden fields, iframe count, and login/payment/urgent keyword extraction
- Benign login portal context check (not over-flagged as high/moderate risk)
- Empty and malformed HTML handling
- Unsupported Content-Type (`application/pdf`), oversized response, timeout, private IP & cloud metadata blocking
- Mid-chain redirect revalidation blocking `127.0.0.1`
- Canonical deduplication across rules + domain intelligence + website content
- Unavailable website inspection mentioned transparently in explanations
- Flask HTML & JSON API integration

*(Verified across the entire repository test suite — **87/87 tests passing** across Days 1–7.)*

---

## 4. Known Limitations

- **Opt-in static HTML only:** JavaScript-rendered SPAs (React/Angular), CAPTCHA walls, and client-side redirects are not executed or inspected.
- **Not a guarantee of safety:** Legitimate sites can still contain password fields, payment wording, or external links, and compromised legitimate sites may look clean structurally.
- **Baseline ML dataset bias:** PhiUSIIL root-homepage bias documented in [day5_evaluation.md](day5_evaluation.md) remains.
- **QCRCL novelty deferred:** OCR surrounding-context extraction, artificial mismatch sample generation, and Context-Route Consistency Learning are reserved for upcoming phases.
