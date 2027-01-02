# Day 11 Report — Adversarial QR Robustness Evaluation

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Evaluation Date:** `2027-01-02`
> **Benchmark Type:** **Controlled Synthetic Image Transformations** (3 safe RFC 2606/5737 URL payloads × 18 transformations = **54 trials**).

---

## 1. Objective & Honesty Statement

This evaluation measures how reliably the existing OpenCV multi-pass QR decoder (`modules/qr_decoder.py`) and downstream URL risk analyzer handle common image degradations and perturbations.

> **Important:** Successful decoding of distorted images does **NOT** prove adversarial robustness against sophisticated physical/digital QR attacks (e.g., Finder-pattern spoofing, halftone camouflage, or maliciously engineered error-correction collisions).

---

## 2. Overall Results (Actual Run)

| Metric | Value |
| :--- | ---: |
| Total Trials | **`54`** (`3` payloads × `18` transformations) |
| Successful Decodes | **`48`** (**`88.89%`**) |
| Failed Decodes | **`6`** (**`11.11%`**) |
| Exact Payload Match (on decoded) | **`48/48` (`100.0%`)** |
| Analysis Completion Rate (on decoded) | **`48/48` (`100.0%`)** |
| Risk-Assessment Consistency (on decoded) | **`48/48` (`100.0%`)** |

Every time a QR code was decoded, it recovered the exact original string and produced the **exact same deterministic risk score and classification**.

![Day 11 Adversarial QR Robustness Chart](day11_robustness_chart.png)

---

## 3. Per-Transformation Breakdown

| Transformation | Category | Trials | Decoded | Decode Rate | Risk Consistent |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `clean_png` | Format | 3 | 3 | 100% | 3/3 |
| `format_jpeg_q90` | Format | 3 | 3 | 100% | 3/3 |
| `format_webp_q80` | Format | 3 | 3 | 100% | 3/3 |
| `format_bmp` | Format | 3 | 3 | 100% | 3/3 |
| `resize_small_120px` | Resize | 3 | 3 | 100% | 3/3 |
| `resize_large_900px` | Resize | 3 | 3 | 100% | 3/3 |
| `jpeg_heavy_q15` | Compression | 3 | 3 | 100% | 3/3 |
| `rotate_10deg` | Rotation | 3 | 3 | 100% | 3/3 |
| `rotate_minus15deg` | Rotation | 3 | 3 | 100% | 3/3 |
| `brightness_dark_0.45` | Brightness | 3 | 3 | 100% | 3/3 |
| `brightness_bright_1.45` | Brightness | 3 | 3 | 100% | 3/3 |
| `contrast_low_0.45` | Contrast | 3 | 3 | 100% | 3/3 |
| `blur_light_r1.2` | Blur | 3 | 3 | 100% | 3/3 |
| **`blur_heavy_r3.5`** | Blur | 3 | **1** | **33.3%** | 1/1 |
| `obstruct_small_10pct` | Obstruction | 3 | 3 | 100% | 3/3 |
| **`obstruct_heavy_30pct`** | Obstruction | 3 | **0** | **0.0%** | 0/0 |
| `noise_moderate_s25` | Noise | 3 | 3 | 100% | 3/3 |
| **`noise_heavy_s65`** | Noise | 3 | **2** | **66.7%** | 2/2 |

---

## 4. Identified Weaknesses & Failure Modes

1. **Heavy Center Obstruction (`30%`, `0/3` decoded):** Exceeds QR Error Correction Level `M` (`~15%` recovery capacity), so decoding correctly fails and returns a clear user-facing error message instead of crashing or returning garbled text.
2. **Heavy Gaussian Blur (`radius=3.5`, `1/3` decoded):** Blurs fine module edges enough that Otsu/adaptive thresholding loses finder-pattern geometry on 2 of 3 payloads.
3. **Heavy Gaussian Noise (`σ=65`, `2/3` decoded):** High-frequency speckle degrades alignment blocks on 1 of 3 payloads.

---

## 5. Limitations & Future Improvements

- Only clean computer-generated QR codes with synthetic perturbations were tested; real smartphone photos with glare, perspective skew, curved posters, or decorative logo overlays were not benchmarked here.
- Future improvements could evaluate **perspective de-warping**, **deblurring preprocessing**, **QR Error Correction Level `Q/H` testing**, and multi-backend fallback (`pyzbar`/`zxing-cpp` when native binaries are installed).
