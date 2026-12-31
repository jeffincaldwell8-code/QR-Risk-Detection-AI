# Day 9 — QCRCL Dataset Statistics & Provenance Report

> **Dataset:** `data/qcrcl_context_route_dataset.csv`
> **Sample Type:** **100% Controlled Synthetic** (`sample_type = "synthetic"`, RFC 2606 reserved domains)
> **Generated:** 2026-12-31 06:11:44 UTC
> **WARNING:** Do **NOT** report metrics from this dataset as real-world phishing performance.

---

## 1. Provenance & Label Definitions

- **Why Synthetic:** No verified public dataset currently pairs real QR poster OCR text with corresponding destination HTML content. Following strict scientific integrity, **no real PhiUSIIL website was assigned a fabricated advertised purpose**.
- **`context_destination_match`:**
  - `1` = Consistent (exact match or compatible purpose pair such as *Education ↔ Login*, *Event info ↔ Registration*, *Shopping ↔ Payment*)
  - `0` = Inconsistent (context-route mismatch)
  - `-1` = Insufficient evidence / unknown (excluded from binary ML training)
- **`phishing_label`:** `-1` (*Unknown / unverified*) for all synthetic rows — mismatch is **never** equated to confirmed phishing.

---

## 2. Cleaning & Validation Counts

| Metric | Count |
| :--- | ---: |
| Raw generated rows | 295 |
| Invalid `context_destination_match` labels removed | 0 |
| Invalid `phishing_label` values removed | 0 |
| Invalid URL rows removed | 0 |
| Duplicate rows removed | 1 |
| **Cleaned total rows** | **294** |

### Match vs Mismatch Distribution
- Consistent (`1`): **`183`**
- Inconsistent (`0`): **`106`**
- Insufficient Evidence / Unknown (`-1`): **`5`**

### Source & Sample Type Distribution
- `sample_source`: `{'qcrcl_controlled_synthetic_v1': 294}`
- `sample_type`: `{'synthetic': 294}`
- `phishing_label`: `{'-1': 294}`

### Mismatch / Pair Type Breakdown

| Type | Count |
| :--- | ---: |
| `compatible_pair` | 120 |
| `exact_match` | 62 |
| `purpose_conflict_banking` | 22 |
| `purpose_conflict_shopping` | 19 |
| `purpose_conflict_event` | 16 |
| `unexpected_payment` | 15 |
| `unexpected_credential_request` | 15 |
| `purpose_conflict_social` | 15 |
| `purpose_conflict_education` | 4 |
| `context_unavailable` | 3 |
| `destination_unavailable` | 2 |
| `compatible_with_redirect` | 1 |

---

## 3. Grouped Train / Validation / Test Splits (Leak-Free)

- **Method:** `GroupShuffleSplit (grouped by context_family + destination_family)` (seed = `42`)
- **Binary rows used for ML:** `289` (excluded `5` unknown `-1` rows)
- **Train:** `184` (`{'0': 67, '1': 117}`)
- **Validation:** `47` (`{'0': 16, '1': 31}`)
- **Locked Test:** `58` (`{'0': 23, '1': 35}`)
- **Group family overlap across splits:** **`0`**
- **Exact URL overlap across splits:** **`8`**

---

## 4. Limitations

- **Synthetic dataset only:** Captures controlled purpose/behavior relationships for pipeline validation, not noisy real-world posters, OCR errors, or adversarial evasion.
- **Small template vocabulary:** Model scores on this dataset measure whether the ML consistency pipeline learns the engineered features without leakage — **not** real-world accuracy.
- **Future requirement:** Real paired QR-poster + destination datasets (with human-verified labels) are required before claiming scientific validation.
