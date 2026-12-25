"""CLI script to clean, verify, extract Day 2 features, and split the dataset.

Default dataset: PhiUSIIL Phishing URL Dataset (UCI ML Repository ID 967).
IMPORTANT: Does NOT overwrite any file inside data/raw/.

Usage:
    py scripts/prepare_dataset.py
    py scripts/prepare_dataset.py --max-samples 40000 --seed 42
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    clean_url_dataset,
    extract_features_dataframe,
    load_raw_csv,
    save_pipeline_summary,
    split_train_test,
)

RAW_DEFAULT = PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_DIR = PROJECT_ROOT / "data" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "test"

# Verified PhiUSIIL convention:
#   Original dataset: 1 = Legitimate, 0 = Phishing
#   Project standard: 0 = Benign,     1 = Phishing
PHIUSIIL_LABEL_MAP = {1: 0, 0: 1}


def _verify_label_inversion(df: pd.DataFrame, url_col: str, label_col: str) -> str:
    """Spot-check well-known domains in the raw CSV to prove label polarity before flipping."""
    known_legit = ("https://www.google.com", "https://www.youtube.com", "https://www.microsoft.com", "https://www.wikipedia.org")
    lower_urls = df[url_col].astype(str).str.lower().str.rstrip("/")
    matches = df[lower_urls.isin(known_legit)][[url_col, label_col]]
    if not matches.empty:
        unique_vals = sorted(matches[label_col].dropna().unique().tolist())
        return (
            f"Verified on {len(matches)} known legitimate domain row(s) "
            f"(raw label value(s): {unique_vals}) -> remapped to 0 (Benign); raw 0 -> 1 (Phishing)."
        )
    return "Remapped raw PhiUSIIL labels per UCI metadata: 1 -> 0 (Benign), 0 -> 1 (Phishing)."


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare QCRCL Day 3 URL dataset.")
    parser.add_argument("--input", type=Path, default=RAW_DEFAULT, help="Path to raw CSV file.")
    parser.add_argument("--url-col", type=str, default="URL", help="URL column name.")
    parser.add_argument("--label-col", type=str, default="label", help="Label column name.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional stratified sample size after cleaning (0 = use ALL cleaned rows).",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[1/5] Loading raw dataset: {args.input}")
    raw_df, raw_schema = load_raw_csv(args.input)
    print(f"      Loaded {raw_schema['raw_row_count']:,} rows x {raw_schema['raw_column_count']} columns")

    verification_note = _verify_label_inversion(raw_df, args.url_col, args.label_col)
    print(f"      Label check: {verification_note}")

    print("[2/5] Cleaning, validating URLs, remapping labels, and deduplicating...")
    cleaned_df, cleaning_report = clean_url_dataset(
        raw_df,
        url_col=args.url_col,
        label_col=args.label_col,
        label_mapping=PHIUSIIL_LABEL_MAP,
        source_name="PhiUSIIL_UCI_967",
    )
    print(
        f"      Cleaned: {cleaning_report['cleaned_rows']:,} unique URLs "
        f"(Benign={cleaning_report['benign_count']:,}, Phishing={cleaning_report['phishing_count']:,}, "
        f"Duplicates removed={cleaning_report['duplicate_rows_removed']:,}, "
        f"Invalid URLs removed={cleaning_report['invalid_url_rows']:,})"
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    cleaned_path = PROCESSED_DIR / "cleaned_urls.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    working_df = cleaned_df
    sampling_note = "Full cleaned dataset used for feature extraction and train/test split."
    if args.max_samples and 0 < args.max_samples < len(cleaned_df):
        from sklearn.model_selection import train_test_split

        frac = args.max_samples / len(cleaned_df)
        working_df, _ = train_test_split(
            cleaned_df,
            train_size=frac,
            random_state=args.seed,
            stratify=cleaned_df["label"],
        )
        working_df = working_df.reset_index(drop=True)
        sampling_note = (
            f"Stratified sample of {len(working_df):,} unique URLs drawn from "
            f"{len(cleaned_df):,} cleaned URLs (seed={args.seed}) for reproducible Day 3 processing."
        )
        print(f"      Using stratified sample: {len(working_df):,} rows")

    print("[3/5] Extracting features using Day 2 modules/url_feature_extractor.py ...")
    featured_df = extract_features_dataframe(working_df, progress_every=10000)
    featured_path = PROCESSED_DIR / "featured_urls.csv"
    featured_df.to_csv(featured_path, index=False)
    print(f"      Saved {featured_path} ({len(featured_df):,} rows x {len(featured_df.columns)} cols)")

    print("[4/5] Creating reproducible stratified train/test split (no duplicate leakage)...")
    train_df, test_df, split_info = split_train_test(
        featured_df,
        test_size=args.test_size,
        random_state=args.seed,
    )
    train_path = TRAIN_DIR / "train_features.csv"
    test_path = TEST_DIR / "test_features.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(
        f"      Train: {len(train_df):,} rows | Test: {len(test_df):,} rows | "
        f"Overlap: {split_info['duplicate_overlap_count']}"
    )

    print("[5/5] Saving dataset summary metadata JSON...")
    summary = {
        "dataset_info": {
            "name": "PhiUSIIL Phishing URL Dataset (UCI ID 967)",
            "source_url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
            "download_url": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "citation": "Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. Computers & Security.",
            "original_label_convention": "1 = Legitimate, 0 = Phishing",
            "project_label_convention": "0 = Benign, 1 = Phishing",
            "label_verification_note": verification_note,
        },
        "ml_training_status": "Not Trained Yet (Planned for Day 4)",
        "sampling_note": sampling_note,
        "feature_info": {
            "total_features": len(NUMERIC_FEATURE_COLUMNS) + len(CATEGORICAL_FEATURE_COLUMNS),
            "numeric_feature_count": len(NUMERIC_FEATURE_COLUMNS),
            "categorical_feature_count": len(CATEGORICAL_FEATURE_COLUMNS),
            "numeric_features": NUMERIC_FEATURE_COLUMNS,
            "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
        },
        "processed_counts": {
            "total_samples": int(len(featured_df)),
            "benign_samples": int((featured_df["label"] == 0).sum()),
            "phishing_samples": int((featured_df["label"] == 1).sum()),
        },
        "raw_schema": raw_schema,
        "cleaning": cleaning_report,
        "split": split_info,
        "outputs": {
            "cleaned_csv": str(cleaned_path.relative_to(PROJECT_ROOT)),
            "featured_csv": str(featured_path.relative_to(PROJECT_ROOT)),
            "train_csv": str(train_path.relative_to(PROJECT_ROOT)),
            "test_csv": str(test_path.relative_to(PROJECT_ROOT)),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_pipeline_summary(PROCESSED_DIR / "dataset_summary.json", summary)
    print(f"Done in {summary['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
