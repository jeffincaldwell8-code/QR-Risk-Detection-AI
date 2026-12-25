"""Automated tests for Day 3 dataset preprocessing and ML pipeline foundation.

Covers:
    - CSV dataset loading & schema inspection
    - Missing URL / missing label handling
    - Duplicate removal (including case/trailing-slash canonical deduplication)
    - Conflicting-label URL removal
    - Invalid label handling & explicit label conversion (e.g., PhiUSIIL 1->0, 0->1)
    - Reusing Day 2 url_feature_extractor inside extract_features_dataframe
    - Stratified train-test splitting & reproducibility (fixed random seed)
    - Duplicate leakage prevention between train and test sets
    - Leak-free scaler metadata fitted strictly on training set
    - Empty dataset handling
"""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    clean_url_dataset,
    convert_label,
    extract_features_dataframe,
    is_valid_dataset_url,
    load_raw_csv,
    split_train_test,
)


class Day3DatasetPreprocessingTestCase(unittest.TestCase):
    """Unit tests verifying Day 3 dataset cleaning, feature extraction, and splitting."""

    def test_csv_dataset_loading(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "sample.csv"
            pd.DataFrame(
                {
                    "URL": ["https://example.com", "http://bad.example.net/login"],
                    "label": [1, 0],
                }
            ).to_csv(csv_path, index=False)

            df, schema = load_raw_csv(csv_path)
            self.assertEqual(len(df), 2)
            self.assertEqual(schema["raw_row_count"], 2)
            self.assertEqual(schema["raw_column_count"], 2)
            self.assertIn("URL", schema["raw_columns"])

    def test_missing_url_and_invalid_url_handling(self):
        raw = pd.DataFrame(
            {
                "URL": [
                    "https://valid.example.org/page",
                    None,
                    "   ",
                    "not a url",
                    "javascript:alert(1)",
                    "http://bad-port.example.com:99999/test",
                    "http://phish.example.net/login",
                ],
                "label": [1, 1, 0, 0, 0, 0, 0],
            }
        )
        cleaned, report = clean_url_dataset(
            raw, url_col="URL", label_col="label", label_mapping={1: 0, 0: 1}
        )
        self.assertEqual(report["missing_url_rows"], 2)
        self.assertEqual(report["invalid_url_rows"], 3)
        self.assertEqual(report["cleaned_rows"], 2)
        self.assertEqual(len(cleaned), 2)

    def test_duplicate_removal_and_conflicting_labels(self):
        raw = pd.DataFrame(
            {
                "URL": [
                    "https://example.org",
                    "https://EXAMPLE.ORG/",  # canonical duplicate, same label
                    "http://conflict.example.net/login",
                    "http://conflict.example.net/login/",  # conflicting label!
                    "http://phish.example.xyz/verify",
                ],
                "label": [1, 1, 1, 0, 0],
            }
        )
        cleaned, report = clean_url_dataset(
            raw, url_col="URL", label_col="label", label_mapping={1: 0, 0: 1}
        )
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(report["conflicting_label_urls_removed"], 2)
        self.assertEqual(report["cleaned_rows"], 2)
        self.assertEqual(sorted(cleaned["label"].tolist()), [0, 1])

    def test_invalid_label_handling_and_conversion(self):
        self.assertEqual(convert_label(1, label_mapping={1: 0, 0: 1}), 0)
        self.assertEqual(convert_label(0, label_mapping={1: 0, 0: 1}), 1)
        self.assertEqual(convert_label("1.0", label_mapping={1: 0, 0: 1}), 0)
        self.assertIsNone(convert_label("unknown", label_mapping={1: 0, 0: 1}))
        self.assertIsNone(convert_label(None, label_mapping={1: 0, 0: 1}))
        self.assertEqual(convert_label("legitimate"), 0)
        self.assertEqual(convert_label("phishing"), 1)

        raw = pd.DataFrame(
            {
                "URL": ["https://a.example.com", "https://b.example.com", "https://c.example.com"],
                "label": [1, "bad_label", 99],
            }
        )
        cleaned, report = clean_url_dataset(
            raw, url_col="URL", label_col="label", label_mapping={1: 0, 0: 1}
        )
        self.assertEqual(report["invalid_label_rows"], 2)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["label"], 0)

    def test_feature_extraction_reuses_day2_extractor(self):
        cleaned = pd.DataFrame(
            {
                "url": [
                    "https://www.example.org/docs/guide?v=1#top",
                    "http://192.0.2.10:8080/login/verify",
                ],
                "label": [0, 1],
                "label_name": ["Benign", "Phishing"],
                "source": ["test", "test"],
            }
        )
        featured = extract_features_dataframe(cleaned)
        self.assertEqual(len(featured), 2)
        for col in NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS:
            self.assertIn(col, featured.columns)

        self.assertEqual(featured.iloc[0]["uses_https"], 1)
        self.assertEqual(featured.iloc[0]["has_fragment"], 1)
        self.assertEqual(featured.iloc[0]["public_suffix"], "org")
        self.assertEqual(featured.iloc[1]["is_ip_address"], 1)
        self.assertEqual(featured.iloc[1]["uses_non_standard_port"], 1)
        self.assertGreaterEqual(featured.iloc[1]["keyword_count"], 2)

    def test_train_test_split_reproducibility_and_no_leakage(self):
        urls = [f"https://benign-{i}.example.org/page" for i in range(40)] + [
            f"http://phish-{i}.example.net/login" for i in range(40)
        ]
        labels = [0] * 40 + [1] * 40
        cleaned = pd.DataFrame(
            {
                "url": urls,
                "label": labels,
                "label_name": ["Benign"] * 40 + ["Phishing"] * 40,
                "source": ["synthetic_test"] * 80,
            }
        )
        featured = extract_features_dataframe(cleaned)
        # Deliberately inject a duplicate URL before splitting to verify defensive leakage check.
        featured_with_dup = pd.concat([featured, featured.iloc[[0]]], ignore_index=True)

        tr1, te1, info1 = split_train_test(featured_with_dup, test_size=0.2, random_state=42)
        tr2, te2, info2 = split_train_test(featured_with_dup, test_size=0.2, random_state=42)

        self.assertEqual(info1["duplicate_overlap_count"], 0)
        self.assertEqual(len(tr1), 64)
        self.assertEqual(len(te1), 16)
        self.assertEqual(info1["train_phishing"], 32)
        self.assertEqual(info1["test_phishing"], 8)
        self.assertEqual(info1["scaler_params"]["fitted_on"], "train_only")
        # Exact reproducibility with same seed
        self.assertEqual(tr1["url"].tolist(), tr2["url"].tolist())
        self.assertEqual(te1["url"].tolist(), te2["url"].tolist())
        self.assertEqual(info1["train_rows"], info2["train_rows"])

    def test_empty_dataset_handling(self):
        empty = pd.DataFrame(columns=["URL", "label"])
        cleaned, report = clean_url_dataset(empty, url_col="URL", label_col="label")
        self.assertTrue(cleaned.empty)
        self.assertEqual(report["cleaned_rows"], 0)

        featured = extract_features_dataframe(cleaned)
        self.assertTrue(featured.empty)
        with self.assertRaises(ValueError):
            split_train_test(featured)

    def test_url_syntax_helper(self):
        self.assertTrue(is_valid_dataset_url("https://www.google.com"))
        self.assertTrue(is_valid_dataset_url("example.org/path"))
        self.assertFalse(is_valid_dataset_url("ftp:broken"))
        self.assertFalse(is_valid_dataset_url("http://has space.com"))


if __name__ == "__main__":
    unittest.main()
