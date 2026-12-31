# Day 9 Research Progress Report — QCRCL Dataset & Experimental Consistency Model

> **Project:** Context-Route Consistency Learning for Explainable QR Code Risk Detection Using AI (QCRCL)
> **Status:** Experimental implementation complete — **requires validation on real paired QR-poster + destination datasets before claiming scientific validation or proven novelty.**

---

## 1. Research Motivation

Traditional URL-only phishing classifiers (such as our Day 5 PhiUSIIL baseline) cannot inspect what a physical or digital QR poster *advertises* to a user. A clean HTTPS site requesting bank credentials looks benign from a URL alone, yet represents a severe **context-route mismatch** when placed under *"Scan to register for a college event."*

Day 9 builds an **experimental learning pipeline** dedicated strictly to predicting **context-route consistency** (`1 = Match`, `0 = Mismatch`), kept **separate** from phishing classification.

---

## 2. Dataset Methodology

- **File:** `data/qcrcl_context_route_dataset.csv` + `data/qcrcl_dataset_metadata.json`
- **Provenance:** **100% controlled synthetic** (`sample_source = "qcrcl_controlled_synthetic_v1"`, `sample_type = "synthetic"`), using RFC 2606 reserved domains (`.example`, `.example.org`, `.example.net`, `.example.com`, `.example.edu`).
- **Why not assign context to PhiUSIIL URLs?** Real PhiUSIIL URLs lack QR poster text. Inventing advertised purposes for real sites would violate research integrity.
- **Counts:** `294` unique cleaned rows (`183` Consistent `1`, `106` Mismatch `0`, `5` Unknown `-1` excluded from binary ML training). `phishing_label = -1` (unverified) for all synthetic rows.
- **Leakage prevention:** `GroupShuffleSplit` on `group_family` (`context_family + destination_family`) produced `Train = 184`, `Val = 47`, `Test = 58` with **`0` group-family overlap** and **`0` URL overlap**.

---

## 3. Feature Engineering (`modules/qcrcl_feature_extractor.py`)

Extracted **25 label-free features** (`22` numeric/binary + `3` categorical):
- Purpose relationship: `purpose_exact_match`, `purpose_compatible`, `purpose_high_conflict`, `purpose_divergent`, `purpose_pair_type`, `context_purpose`, `destination_purpose`
- Content & action cues: `keyword_overlap_ratio`, `shared_keyword_count`, `action_behavior_aligned`, `banking_ctx_and_dst`, `event_ctx_and_dst`, `registration_ctx_and_dst`, `education_ctx_and_dst`
- Risk/behavior context: `sensitive_form_present`, `password_field_present`, `payment_request_present`, `external_form_action`, `context_available`, `destination_purpose_unknown`, `website_content_available`, `redirect_hostname_changed`, `https_downgrade`, `url_risk_indicator_count`, `domain_risk_indicator_count`
- **No ground-truth leakage:** `context_destination_match`, `mismatch_type`, and `phishing_label` are strictly excluded.

---

## 4. Model Architecture & Training Methodology

Three scikit-learn `Pipeline` classifiers (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`, `class_weight="balanced"`) trained via **5-fold `GroupKFold`** CV on `Train` (`184`) and compared on `Validation` (`47`):
- **Logistic Regression:** CV F1 `0.9867 ± 0.0112`, Val F1 `0.9667`, Val Acc `0.9574`, AUC `1.0000`
- **Decision Tree *(selected)*:** CV F1 `0.9867 ± 0.0112`, Val F1 `1.0000`, Val Acc `1.0000`, AUC `1.0000`
- **Random Forest:** CV F1 `0.9921 ± 0.0097`, Val F1 `0.9667`, Val Acc `0.9574`, AUC `0.9879`

Selected **`Decision Tree`** (`models/qcrcl_consistency_model.pkl`, `2.8 KB`) was refitted on `Train + Val` (`231` rows). The Day 5 phishing model (`models/phishing_url_model.pkl`) remained completely untouched.

---

## 5. Evaluation & Baseline Comparison (`58` Grouped Synthetic Test Pairs)

See full tables and plots in [day9_qcrcl_evaluation.md](day9_qcrcl_evaluation.md), `day9_qcrcl_confusion_matrix.png`, and `day9_qcrcl_model_comparison.png`.
- **Day 5 URL-only model (proxy):** `Acc = 0.3966` (no access to context + deep-path bias)
- **Day 8 rule-based consistency:** `Acc = 0.9138`, `F1 = 0.9231`
- **Day 9 QCRCL ML (`Decision Tree`):** `Acc = 1.0000`, `F1 = 1.0000`, `Mismatch Recall = 1.0000` *(on clean controlled synthetic pairs — expected ceiling on template-aligned features; NOT real-world generalization!)*

---

## 6. Current Limitations

- **Synthetic data only:** Real OCR noise, paraphrased posters, adversarial spoofing, and multi-language flyers are NOT represented yet.
- **High synthetic score warning:** A `1.0000` score on a small 58-row synthetic test set reflects separability of the engineered `purpose_*` features on clean synthetic templates — **not** proof of real-world accuracy or scientific novelty.
- **Separate Day 5 model bias:** PhiUSIIL deep-path bias remains, so naïve OR-combination triggers false alarms on benign deep-path URLs.

---

## 7. Future Work

1. Collect or curate a **real, human-labeled paired dataset** of QR poster images + OCR context + destination HTML snapshots.
2. Add **semantic text similarity embeddings** (e.g., `sentence-transformers`, already installed locally!) to handle paraphrased context where exact keyword overlap is low.
3. Introduce **realistic noisy & adversarial mismatch samples** and evaluate with cross-source validation and probability calibration.
4. Benchmark the calibrated fusion of phishing detection + consistency learning against single-modality baselines.
