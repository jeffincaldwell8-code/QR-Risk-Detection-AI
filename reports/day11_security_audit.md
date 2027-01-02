# Day 11 Report — Application Security Audit & Hardening

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Audit Date:** `2027-01-02`
> **Scope:** Flask backend (`app.py`), QR decoder (`modules/qr_decoder.py`), SSRF/redirect guards (`modules/redirect_analyzer.py`), website content inspector (`modules/website_content_analyzer.py`), ML predictors (`modules/ml_predictor.py`, `modules/qcrcl_predictor.py`), report generator (`modules/report_generator.py`), and HTML templates.

---

## 1. Security Controls Verified

| Control Area | Implementation | Status |
| :--- | :--- | :--- |
| File upload validation | Extension allowlist (`PNG, JPG, JPEG, WEBP, BMP, GIF`), `secure_filename()`, null-byte filename rejection, Pillow byte verification | Pass |
| Path traversal defense | UUID-generated server filenames + `SAFE_STORED_FILENAME_RE` on `/uploads/<filename>` + `saved_path.resolve().parent == UPLOAD_FOLDER.resolve()` containment check | Pass |
| File size restriction | `MAX_CONTENT_LENGTH = 5 MB` (returns HTTP `413`) | Pass |
| Decompression-bomb guard | `MAX_IMAGE_PIXELS = 25,000,000`, `MAX_IMAGE_DIMENSION = 8,000 px`, `DecompressionBombWarning` escalated to error in both `app.py` and `modules/qr_decoder.py` | Pass |
| Malformed image handling | Corrupt/spoofed/empty files rejected cleanly and deleted immediately from `uploads/` | Pass |
| URL & scheme validation | HTTP/HTTPS only; unsafe schemes (`javascript:`, `data:`, `file:`) displayed strictly as inert escaped plain text | Pass |
| CRLF / control character guard | `validate_safe_target_url()` blocks ASCII control chars (`< 32`, `127`, `\r`, `\n`, `\x00`) before parsing or probing | Pass |
| SSRF & private IP blocking | Blocks localhost, RFC 1918 private, loopback, link-local, multicast, reserved, unspecified, IPv4-mapped IPv6, and cloud metadata IPs (`169.254.169.254`, `metadata.google.internal`) on **every hop** | Pass |
| Network limits | Opt-in only; `4s` redirect timeout (clamped `[0.5, 10.0]`), max `5` hops (clamped `[0, 10]`), `16 KB` redirect body cap, `256 KB` HTML body cap, `text/html`/`application/xhtml+xml` MIME allowlist | Pass |
| Active content safety | Never executes downloaded JavaScript, never submits forms, never logs in, never auto-opens decoded URLs | Pass |
| ML output bounds validation | Validates `predict()` shape & class in `{0, 1}`, and `predict_proba()` finiteness (`math.isfinite`) & range `[0.0, 1.0]` in both `ml_predictor.py` and `qcrcl_predictor.py` | Pass |
| Manual context sanitization | Control characters stripped and capped at `1,000` characters server-side | Pass |
| Report endpoint hardening | `/api/report/<fmt>` enforces `512 KB` payload cap (`413`), strict JSON/dict validation (`400`), control-character stripping, length capping, and safe exception handling (`500` without stack traces) | Pass |
| HTTP security headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `X-XSS-Protection: 0`, `Permissions-Policy`, `Content-Security-Policy` (`object-src 'none'`, `frame-ancestors 'none'`, `base-uri 'self'`, `form-action 'self'`), and `Cache-Control: no-store` on `/api/*`, `/scan`, and `/health` | Pass |
| Secret & error exposure | Custom `404`/`413`/`500` handlers hide stack traces; `build_sanitized_report()` strips internal keys and filenames | Pass |

---

## 2. Specific Hardening Improvements Added on Day 11

1. **Image Decompression-Bomb Protection** (`app.py`, `modules/qr_decoder.py`) — Previously unguarded; now caps pixel count (`25 MP`) and dimensions (`8,000 px`) and escalates Pillow bomb warnings into clean rejection errors.
2. **CRLF / Control Character Blocking & Bound Clamping** (`modules/redirect_analyzer.py`) — Rejects embedded control chars in URLs prior to parsing/DNS resolution and enforces safe bounds on `max_hops`, `timeout`, and `max_bytes`.
3. **ML Prediction Output Validation** (`modules/ml_predictor.py`, `modules/qcrcl_predictor.py`) — Rejects non-binary class labels, wrong shapes, `NaN`/`Inf`, or out-of-range probabilities instead of propagating corrupt values.
4. **Hardened Security Response Headers** (`app.py`) — Added `Content-Security-Policy`, `X-XSS-Protection: 0`, `Permissions-Policy`, and `Cache-Control: no-store` for `/api/*`, `/scan`, and `/health`.
5. **Report Endpoint & Upload Containment Hardening** (`app.py`, `modules/report_generator.py`) — Added `512 KB` payload cap, control-char stripping, null-byte filename check, and `resolve().parent` containment verification.
6. **Independent Pipeline Stage Isolation** (`app.py`) — Wrapped optional/ML stages in defensive `try/except` blocks so one failing module surfaces in `module_execution_status` and `missing_or_inconclusive` without crashing independent checks.

---

## 3. Remaining Security Limitations (Honest Disclosure)

- **DNS Rebinding TOCTOU:** Resolving and validating IPs immediately before each hop mitigates most SSRF attacks, but full IP pinning requires a dedicated egress proxy or firewall in production.
- **No Automated Upload Retention Cleanup:** Validly decoded preview images remain in `uploads/` for preview rendering until manually cleared.
- **CSP `'unsafe-inline'` for Styles:** Allowed for progress-bar inline widths; removing it would require moving dynamic meter widths to JS/CSS variables.
- **No Authentication / Rate Limiting:** Designed for local B.Tech mini-project demonstration, not direct public internet exposure.
- **Not 100% Secure:** No automated web application or phishing detector can claim 100% security or zero false negatives.
