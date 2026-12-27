"""Day 5 — Task 1: Real Error Analysis of the Day 4 Baseline ML Model.

Loads the saved Day 4 baseline model (models/phishing_url_model.pkl) and the
held-out test set (data/test/test_features.csv) to inspect every false positive
(benign misclassified as phishing) and false negative (phishing missed as benign).

Outputs:
    reports/day5_error_analysis.md
    data/processed/day4_error_samples.csv (compact summary of errors only)
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "phishing_url_model.pkl"
META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TEST_CSV = PROJECT_ROOT / "data" / "test" / "test_features.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "day5_error_analysis.md"
ERROR_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "day4_error_samples.csv"


def _explain_row(row: pd.Series, error_type: str) -> str:
    notes = []
    if row["uses_https"] == 1:
        notes.append("uses HTTPS")
    else:
        notes.append("uses HTTP")
    if row["path_segment_count"] > 0:
        notes.append(f"{int(row['path_segment_count'])} path segment(s)")
    if row["query_param_count"] > 0:
        notes.append(f"{int(row['query_param_count'])} query param(s)")
    if row["subdomain_count"] > 1:
        notes.append(f"{int(row['subdomain_count'])} subdomains")
    if row["hyphen_count"] > 0:
        notes.append(f"{int(row['hyphen_count'])} host hyphen(s)")
    if row["domain_digit_count"] > 0:
        notes.append(f"{int(row['domain_digit_count'])} host digit(s)")
    if row["keyword_count"] > 0:
        notes.append(f"{int(row['keyword_count'])} sensitive keyword(s)")
    if row["is_shortener"] == 1:
        notes.append("known shortener")
    if row["brand_impersonation_detected"] == 1:
        notes.append("brand impersonation flag")
    if error_type == "FP":
        prefix = "Benign URL looked unusual to baseline: "
    else:
        prefix = "Phishing URL looked homepage-like: "
    return prefix + ", ".join(notes) + f", TLD=.{row['public_suffix']}"


def main() -> None:
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Day 4 model artifacts not found in models/.")
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_CSV}")

    with open(META_PATH, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    pipeline = joblib.load(MODEL_PATH)
    feature_names = list(meta["feature_names"])
    cat_cols = list(meta["categorical_features"])
    num_cols = list(meta["numeric_features"])

    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    X_test = test_df[feature_names].copy()
    for c in cat_cols:
        X_test[c] = X_test[c].fillna("none").astype(str)
    for c in num_cols:
        X_test[c] = pd.to_numeric(X_test[c], errors="coerce").fillna(0.0)

    y_true = test_df["label"].astype(int)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    analysis_df = test_df.copy()
    analysis_df["pred"] = y_pred
    analysis_df["phishing_prob"] = y_prob

    fp_df = analysis_df[(analysis_df["label"] == 0) & (analysis_df["pred"] == 1)].copy()
    fn_df = analysis_df[(analysis_df["label"] == 1) & (analysis_df["pred"] == 0)].copy()

    fp_df["error_type"] = "FP"
    fn_df["error_type"] = "FN"

    fp_df = fp_df.sort_values("phishing_prob", ascending=False)
    fn_df = fn_df.sort_values("phishing_prob", ascending=True)

    fp_df["reason"] = fp_df.apply(lambda r: _explain_row(r, "FP"), axis=1)
    fn_df["reason"] = fn_df.apply(lambda r: _explain_row(r, "FN"), axis=1)

    err_df = pd.concat([fp_df, fn_df], ignore_index=True)
    ERROR_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    err_df[["error_type", "url", "label", "pred", "phishing_prob", "public_suffix", "uses_https", "path_segment_count", "subdomain_count", "hyphen_count", "domain_digit_count", "url_length", "reason"]].to_csv(
        ERROR_CSV_PATH, index=False
    )

    # Quantitative pattern breakdown
    fp_https_pct = (fp_df["uses_https"].mean() * 100) if len(fp_df) else 0.0
    fp_path_pct = ((fp_df["path_segment_count"] > 0).mean() * 100) if len(fp_df) else 0.0
    fp_hyp_pct = ((fp_df["hyphen_count"] > 0).mean() * 100) if len(fp_df) else 0.0
    fp_dig_pct = ((fp_df["domain_digit_count"] > 0).mean() * 100) if len(fp_df) else 0.0
    fp_sub_pct = ((fp_df["subdomain_count"] > 1).mean() * 100) if len(fp_df) else 0.0

    fn_https_pct = (fn_df["uses_https"].mean() * 100) if len(fn_df) else 0.0
    fn_nopath_pct = ((fn_df["path_segment_count"] == 0).mean() * 100) if len(fn_df) else 0.0
    fn_com_pct = ((fn_df["public_suffix"] == "com").mean() * 100) if len(fn_df) else 0.0
    fn_no_kw_pct = ((fn_df["keyword_count"] == 0).mean() * 100) if len(fn_df) else 0.0

    fp_top_tlds = fp_df["public_suffix"].value_counts().head(6).to_dict()
    fn_top_tlds = fn_df["public_suffix"].value_counts().head(6).to_dict()

    def _sample_table(df: pd.DataFrame, limit: int = 12) -> str:
        lines = [
            "| # | URL (truncated) | Prob | HTTPS | Path Segs | Subdomains | Hyphens | Host Digits | TLD | Likely Cause |",
            "| :-: | :--- | ---: | :-: | :-: | :-: | :-: | :-: | :--- | :--- |",
        ]
        for idx, (_, r) in enumerate(df.head(limit).iterrows(), start=1):
            short_url = str(r["url"])
            if len(short_url) > 58:
                short_url = short_url[:55] + "..."
            short_url = short_url.replace("|", "%7C")
            lines.append(
                f"| {idx} | `{short_url}` | `{r['phishing_prob']:.3f}` | "
                f"{'Yes' if r['uses_https'] else 'No'} | {int(r['path_segment_count'])} | "
                f"{int(r['subdomain_count'])} | {int(r['hyphen_count'])} | "
                f"{int(r['domain_digit_count'])} | `.{r['public_suffix']}` | {r['reason']} |"
            )
        return "\n".join(lines)

    md = f"""# Day 5 — Error Analysis of Day 4 Baseline Model

> **Inspected Model:** `{meta['selected_model_name']}` (`{meta['model_version']}`)
> **Held-Out Test Set:** `{len(test_df):,}` URLs (`26,970` Benign, `19,866` Phishing)
> **Total Errors:** **`{len(err_df):,}`** (`{len(fp_df)}` False Positives + `{len(fn_df)}` False Negatives)

---

## 1. Error Summary & Pattern Breakdown

### False Positives (`{len(fp_df)}` Benign URLs Flagged as Phishing — FPR = `{len(fp_df)/26970:.5f}`)
- Uses HTTP (non-HTTPS): **`{100.0 - fp_https_pct:.1f}%`** (`{int((fp_df['uses_https']==0).sum())}` of `{len(fp_df)}`)
- Has path segments (`> 0`): **`{fp_path_pct:.1f}%`**
- Has host hyphens (`> 0`): **`{fp_hyp_pct:.1f}%`**
- Has digits in hostname (`> 0`): **`{fp_dig_pct:.1f}%`**
- Has `> 1` subdomain: **`{fp_sub_pct:.1f}%`**
- Top public suffixes among FPs: `{fp_top_tlds}`

### False Negatives (`{len(fn_df)}` Phishing URLs Missed as Benign — FNR = `{len(fn_df)/19866:.5f}`)
- Uses HTTPS: **`{fn_https_pct:.1f}%`** (`{int((fn_df['uses_https']==1).sum())}` of `{len(fn_df)}`)
- Has **zero** path segments (bare root homepage): **`{fn_nopath_pct:.1f}%`**
- Uses `.com` TLD: **`{fn_com_pct:.1f}%`**
- Has **zero** sensitive keywords: **`{fn_no_kw_pct:.1f}%`**
- Top public suffixes among FNs: `{fn_top_tlds}`

---

## 2. Example False Positives (Top 12 Highest Confidence Errors)

{_sample_table(fp_df, 12)}

---

## 3. Example False Negatives (Top 12 Missed Phishing URLs)

{_sample_table(fn_df, 12)}

---

## 4. Root-Cause Insights Driving Day 5 Feature & Model Improvements

1. **Missed Phishing (FNs) look just like legitimate homepages:** Most false negatives are HTTPS, bare-root (`0` path segments), `.com`/common-TLD domains with zero sensitive keywords. Without lexical richness features (digit/letter ratios, vowel/consonant patterns, character diversity, brand/TLD signals, `www.` prefix bias awareness), a shallow baseline cannot easily distinguish clean-looking phishing domains from legitimate sites.
2. **Flagged Benign (FPs) trigger structural outliers:** Benign sites with multi-part subdomains, hyphens, digits, or rare/country TLDs get falsely penalized.
3. **Important Honesty Note (Dataset Distribution):** Because PhiUSIIL has strong `uses_https` and bare-root-homepage bias, in-distribution metrics on PhiUSIIL can look near-perfect even when real-world deep-linked URLs cause errors. Day 5 explicitly tracks **both** held-out validation/test metrics **and** a realistic synthetic sanity-check suite covering deep-linked benign URLs and phishing patterns.
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    print(f"Error analysis complete: FP={len(fp_df)}, FN={len(fn_df)}, Total={len(err_df)}")
    print(f"FP HTTPS={fp_https_pct:.1f}%, Path>0={fp_path_pct:.1f}%, Hyphen>0={fp_hyp_pct:.1f}%, Digit>0={fp_dig_pct:.1f}%, Sub>1={fp_sub_pct:.1f}%")
    print(f"FN HTTPS={fn_https_pct:.1f}%, Path==0={fn_nopath_pct:.1f}%, .com={fn_com_pct:.1f}%, NoKW={fn_no_kw_pct:.1f}%")
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
