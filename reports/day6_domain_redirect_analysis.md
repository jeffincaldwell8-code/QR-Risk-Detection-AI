# Day 6 Report — Domain Intelligence & Safe Redirect Analysis

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Status:** Day 6 complete — **QCRCL context-route consistency novelty is NOT implemented yet.**

---

## 1. Objective

Extend the Day 1–5 QR risk detection application with offline **domain intelligence** and opt-in, SSRF-hardened **redirect chain inspection** so shortened URLs, hostname changes, and HTTPS downgrades can be surfaced without double-counting features or changing the Day 5 ML model schema.

---

## 2. Modules Implemented

### `modules/domain_intelligence.py`
Reuses `modules/url_feature_extractor.py` (strictly offline, zero network calls, zero paid APIs):
- Extracts registered domain (via offline `tldextract` PSL snapshot), normalized hostname, subdomain count, hostname/domain length, dot/hyphen/digit counts, digit ratio, Shannon entropy, max consonant run, IP version, punycode, shortener status, HTTPS status, TLD markers (`has_suspicious_tld`, `is_institutional_tld`), suspicious path/query patterns, and brand naming matches.
- Outputs `domain`, `normalized_hostname`, `domain_features`, `suspicious_indicators`, `indicator_count`, `domain_analysis_status`, `domain_risk_level`, and `summary`.
- Explicitly notes that **domain naming patterns alone cannot prove malicious intent**.

### `modules/redirect_analyzer.py`
Controlled, opt-in hop-by-hop redirect inspector using `requests` (`allow_redirects=False`) and `socket.getaddrinfo`:
- **Protocol Restriction:** HTTP and HTTPS only.
- **Timeout:** `4.0` seconds per hop (`DEFAULT_TIMEOUT_SECONDS`).
- **Max Hops:** `5` redirects (`MAX_REDIRECT_HOPS`) + loop detection.
- **Response Size Cap:** `16 KB` streaming cap (`HEAD` first, capped `GET` fallback only on `403`/`405`/`501`); no JS execution, no file saving.
- **SSRF / DNS-Rebinding Protections (pre-flight on every hop):**
  - Blocks `localhost`, `*.localhost`, `*.local`, `*.internal`, `metadata.google.internal`, and cloud metadata IPs (`169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`).
  - Resolves hostnames immediately before each hop and blocks **every** non-global IP (`private`, `loopback`, `link_local`, `multicast`, `reserved`, `unspecified`, including IPv4-mapped IPv6 `::ffff:127.0.0.1`).
- **Findings Reported:** redirect count, full hop-by-hop chain, original vs final hostname, hostname change warning, shortened URL redirection, excessive redirects / loops, and **HTTPS-to-HTTP downgrade** detection.
- **Non-Malicious Failure Handling:** unreachable hosts and timeouts return calm informational statuses (`"unreachable"`, `"timeout"`) rather than flagging sites malicious.

---

## 3. Separation of Outputs (No Double-Counting)

The Flask pipeline preserves Day 5's `42`-feature ML schema unchanged and keeps outputs strictly separated:
1. **ML Prediction & Probability** (`ml_prediction`) — Day 5 `Tuned Random Forest (42f)`
2. **Rule-Based Risk Score (`0–100`)** (`analysis`) — Day 2 deterministic offline rules
3. **Domain Intelligence Indicators** (`domain_intelligence`) — Day 6 offline hostname findings (not re-added into the rule score)
4. **Redirect Analysis Findings** (`redirect_analysis`) — Day 6 opt-in runtime checks (only genuinely new runtime threats such as HTTPS downgrade, blocked unsafe hops, or excessive redirects elevate overall concern)
5. **Overall Preliminary Security Assessment** (`overall`) — Combined status + plain-language explanation + safety warning

---

## 4. Test Coverage (`tests/test_day6_domain_redirect.py`)

All redirect tests use **mocked DNS resolvers and mocked HTTP requesters** (zero live requests to phishing sites).
Covered scenarios:
- Normal domains, suspicious hostname patterns, IP-based URLs, punycode domains, URL shortener detection, invalid URLs
- Offline disabled mode, no redirect, multi-hop redirect chain with hostname change & shortener detection
- HTTPS-to-HTTP downgrade warning
- Excessive redirect chain halting
- Timeout handling & DNS failure (not marked malicious)
- Unsafe destinations blocked (`127.0.0.1`, `localhost`, `10.0.0.5`, `192.168.1.1`, `169.254.169.254`, `metadata.google.internal`, `::1`, `::ffff:127.0.0.1`, `file:///`, `javascript:`)
- Redirect hop to private/local hostname halted mid-chain
- Flask HTML integration showing Day 6 warnings (plain text, non-clickable links)
- Graceful Flask API operation when the ML model is missing

*(Actual test run result recorded after verification: **76/76 tests passed** across Days 1–6 — see final summary.)*

---

## 5. Known Limitations

- Practical DNS rebinding defense validates resolved IPs immediately before every hop; production deployments should pair this with outbound egress IP-pinning/firewall controls.
- Redirect analysis is **opt-in** and HTTP-header-based only — JavaScript redirects (`window.location`), HTML `<meta refresh>` redirects, and CAPTCHA-gated pages are not followed.
- No WHOIS/domain-age or paid threat-intelligence API lookups are required or enabled.
- The Day 5 ML model's PhiUSIIL structural bias remains documented in [day5_evaluation.md](day5_evaluation.md).
- The final **QCRCL** novelty (OCR context extraction + context-route consistency learning) is still deferred to later phases.
