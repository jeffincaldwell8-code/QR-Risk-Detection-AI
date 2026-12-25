# QCRCL — Day 3 Dataset Analysis Report

> **Generated:** 2026-12-25 07:41:48 UTC
> **Status:** Real processed output — **no ML model trained yet** (training begins on Day 4).

---

## 1. Dataset Source & Licensing

- **Name:** PhiUSIIL Phishing URL Dataset (UCI ID 967)
- **Source URL:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Direct Download URL:** https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Original Label Convention:** 1 = Legitimate, 0 = Phishing
- **Project Label Convention:** `0 = Benign`, `1 = Phishing`
- **Label Verification:** Remapped raw PhiUSIIL labels per UCI metadata: 1 -> 0 (Benign), 0 -> 1 (Phishing).
- **Sampling Note:** Full cleaned dataset used for feature extraction and train/test split.

---

## 2. Raw Schema & Cleaning Summary

| Metric | Count |
| :--- | ---: |
| Raw rows loaded | 235,795 |
| Raw columns | 56 |
| Missing URL rows removed | 0 |
| Missing label rows removed | 0 |
| Invalid label rows removed | 0 |
| Invalid / non-HTTP URL rows removed | 0 |
| Conflicting-label URLs removed | 2 |
| Duplicate URL rows removed | 1,613 |
| **Cleaned unique URLs** | **234,180** |

### Missing Values in Raw Dataset
- None detected in raw dataset.

### Missing Values in Processed Dataset
- None (0 missing values across all processed columns).

---

## 3. Processed Dataset Class Distribution

| Class | Label | Count | Percentage |
| :--- | :---: | ---: | ---: |
| Benign | `0` | 134,849 | 57.58% |
| Phishing | `1` | 99,331 | 42.42% |
| **Total** | — | **234,180** | **100.00%** |

- **Class Imbalance Ratio (majority : minority):** `1.36 : 1`
- Mild imbalance — stratified splitting preserves the exact ratio in train and test sets, and Day 4 models should also consider `class_weight="balanced"` and precision/recall/F1 metrics (not accuracy alone).

---

## 4. Extracted Features (32 total)

Reused directly from Day 2's `modules/url_feature_extractor.py`:

- **Numerical / Binary Features (30):** `is_parseable`, `url_length`, `domain_length`, `subdomain_count`, `dot_count`, `hyphen_count`, `total_hyphen_count`, `digit_count`, `domain_digit_count`, `special_char_count`, `path_segment_count`, `query_param_count`, `has_fragment`, `uses_https`, `assumed_scheme`, `is_ip_address`, `has_at_symbol`, `at_in_authority`, `has_suspicious_encoding`, `percent_encoded_count`, `is_punycode`, `has_suspicious_domain_pattern`, `domain_entropy`, `uses_non_standard_port`, `is_shortener`, `keyword_count`, `has_double_slash_in_path`, `has_whitespace_or_control`, `is_private_or_local`, `brand_impersonation_detected`
- **Categorical Features (2):** `scheme`, `public_suffix`

### Feature Statistics

| Feature | Data Type | Mean | Std | Min | Median | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `is_parseable` | `int64` | 1.000 | 0.000 | 1.00 | 1.00 | 1.00 |
| `url_length` | `int64` | 35.243 | 41.273 | 14.00 | 28.00 | 6097.00 |
| `domain_length` | `int64` | 21.444 | 9.100 | 4.00 | 20.00 | 110.00 |
| `subdomain_count` | `int64` | 1.071 | 0.530 | 0.00 | 1.00 | 10.00 |
| `dot_count` | `int64` | 2.166 | 0.598 | 1.00 | 2.00 | 11.00 |
| `hyphen_count` | `int64` | 0.279 | 0.748 | 0.00 | 0.00 | 26.00 |
| `total_hyphen_count` | `int64` | 0.347 | 1.523 | 0.00 | 0.00 | 286.00 |
| `digit_count` | `int64` | 1.864 | 11.917 | 0.00 | 0.00 | 2011.00 |
| `domain_digit_count` | `int64` | 0.872 | 2.770 | 0.00 | 0.00 | 67.00 |
| `special_char_count` | `int64` | 6.264 | 4.899 | 4.00 | 5.00 | 775.00 |
| `path_segment_count` | `int64` | 0.246 | 0.866 | 0.00 | 0.00 | 33.00 |
| `query_param_count` | `int64` | 0.059 | 0.511 | 0.00 | 0.00 | 51.00 |
| `has_fragment` | `int64` | 0.004 | 0.059 | 0.00 | 0.00 | 1.00 |
| `uses_https` | `int64` | 0.781 | 0.414 | 0.00 | 1.00 | 1.00 |
| `assumed_scheme` | `int64` | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 |
| `is_ip_address` | `int64` | 0.003 | 0.051 | 0.00 | 0.00 | 1.00 |
| `has_at_symbol` | `int64` | 0.006 | 0.080 | 0.00 | 0.00 | 1.00 |
| `at_in_authority` | `int64` | 0.000 | 0.007 | 0.00 | 0.00 | 1.00 |
| `has_suspicious_encoding` | `int64` | 0.002 | 0.041 | 0.00 | 0.00 | 1.00 |
| `percent_encoded_count` | `int64` | 0.025 | 0.839 | 0.00 | 0.00 | 149.00 |
| `is_punycode` | `int64` | 0.001 | 0.025 | 0.00 | 0.00 | 1.00 |
| `has_suspicious_domain_pattern` | `int64` | 0.061 | 0.239 | 0.00 | 0.00 | 1.00 |
| `domain_entropy` | `float64` | 2.706 | 0.605 | -0.00 | 2.84 | 4.65 |
| `uses_non_standard_port` | `int64` | 0.000 | 0.008 | 0.00 | 0.00 | 1.00 |
| `is_shortener` | `int64` | 0.003 | 0.055 | 0.00 | 0.00 | 1.00 |
| `keyword_count` | `int64` | 0.051 | 0.274 | 0.00 | 0.00 | 5.00 |
| `has_double_slash_in_path` | `int64` | 0.002 | 0.042 | 0.00 | 0.00 | 1.00 |
| `has_whitespace_or_control` | `int64` | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 |
| `is_private_or_local` | `int64` | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 |
| `brand_impersonation_detected` | `int64` | 0.011 | 0.102 | 0.00 | 0.00 | 1.00 |

### Top Feature Correlations with Label (`1 = Phishing`)

- `uses_https`: `-0.6172`
- `domain_digit_count`: `+0.3455`
- `path_segment_count`: `+0.3303`
- `hyphen_count`: `+0.3053`
- `domain_length`: `+0.2837`
- `has_suspicious_domain_pattern`: `+0.2516`
- `special_char_count`: `+0.2424`
- `url_length`: `+0.2263`
- `total_hyphen_count`: `+0.2015`
- `keyword_count`: `+0.1936`

### Categorical Highlights

- **Schemes:** `https` (182,867), `http` (51,313)
- **Top 10 Public Suffixes:** `com` (112,006), `org` (18,776), `net` (7,034), `app` (6,441), `co` (5,182), `co.uk` (4,084), `io` (3,992), `de` (3,985), `ru` (3,822), `dev` (2,314)

---

## 5. Reproducible Train / Test Split

- **Method:** `stratified`
- **Ratio:** `80% Train` / `20% Test`
- **Random Seed:** `42`
- **Train Rows:** 187,344 (Benign: 107,879, Phishing: 79,465, Phishing %: 42.42%)
- **Test Rows:** 46,836 (Benign: 26,970, Phishing: 19,866, Phishing %: 42.42%)
- **Duplicate URL Overlap Between Train & Test:** `0`
- **Leak-Free Scaling:** `StandardScaler` parameters fitted **strictly on training numeric features only** and saved inside `data/processed/dataset_summary.json`.

---

## 6. Generated Visualizations

- `reports/plots/class_distribution.png`
- `reports/plots/url_length_by_class.png`
- `reports/plots/https_usage_by_class.png`
- `reports/plots/feature_comparison.png`
- `reports/plots/correlation_matrix.png`

---

## 7. Known Limitations

- PhiUSIIL is a URL/website dataset (not exclusively QR-code-captured URLs), so domain/URL distributions may differ from real-world mobile QR phishing campaigns (e.g., shorteners, UPI, PDF lures).
- Because phishing and benign URLs are curated in a single snapshot (2023/2024), temporal drift is possible when evaluating against newer attacks.
- Single-source dataset: external cross-dataset validation is planned in future phases to measure generalization.
- Features extracted here are **offline lexical/domain features only** — no live HTML, SSL/TLS, redirect chain, or surrounding QR visual/OCR context yet.
- The **QCRCL novelty** (Context-Route Consistency Learning) is **not** implemented in Day 3.
