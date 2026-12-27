"""Dataset Preprocessing and ML Pipeline Foundation Module (Day 3).

Responsibilities:
    - Load CSV URL datasets safely without modifying raw files
    - Validate required URL and label columns and inspect data types
    - Detect missing values, malformed/invalid URLs, and invalid label values
    - Normalize URLs carefully (trimming whitespace, removing invisible chars)
    - Remove duplicate URLs (canonical case-insensitive host check)
    - Convert verified labels into project standard (0 = Benign, 1 = Phishing)
    - Reuse Day 2's ``modules.url_feature_extractor.extract_url_features``
      for consistent feature extraction across training and live inference
    - Perform reproducible, stratified train-test splitting with zero duplicate leakage
    - Fit a StandardScaler strictly on training numeric features ONLY (no leakage)
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from modules.url_feature_extractor import extract_url_features

# Project-standard numeric feature columns extracted from Day 2's feature extractor.
NUMERIC_FEATURE_COLUMNS: List[str] = [
    "is_parseable",
    "url_length",
    "domain_length",
    "subdomain_count",
    "dot_count",
    "hyphen_count",
    "total_hyphen_count",
    "digit_count",
    "domain_digit_count",
    "special_char_count",
    "path_segment_count",
    "query_param_count",
    "has_fragment",
    "uses_https",
    "assumed_scheme",
    "is_ip_address",
    "has_at_symbol",
    "at_in_authority",
    "has_suspicious_encoding",
    "percent_encoded_count",
    "is_punycode",
    "has_suspicious_domain_pattern",
    "domain_entropy",
    "uses_non_standard_port",
    "is_shortener",
    "keyword_count",
    "has_double_slash_in_path",
    "has_whitespace_or_control",
    "is_private_or_local",
    "brand_impersonation_detected",
]

CATEGORICAL_FEATURE_COLUMNS: List[str] = [
    "scheme",
    "public_suffix",
]

# Day 5 extended structural/lexical features (kept separate to preserve Day 3/4 schema).
DAY5_NUMERIC_FEATURE_COLUMNS: List[str] = [
    "path_length",
    "query_length",
    "url_entropy",
    "domain_digit_ratio",
    "url_special_char_ratio",
    "has_suspicious_path_or_query",
    "has_suspicious_tld",
    "is_institutional_tld",
    "max_consonant_run",
    "has_www_prefix",
]

EXTENDED_NUMERIC_FEATURE_COLUMNS: List[str] = (
    NUMERIC_FEATURE_COLUMNS + DAY5_NUMERIC_FEATURE_COLUMNS
)

# Accepted string label synonyms when importing general CSV datasets.
_STRING_LABEL_MAP: Dict[str, int] = {
    "benign": 0,
    "legitimate": 0,
    "legit": 0,
    "safe": 0,
    "good": 0,
    "phishing": 1,
    "malicious": 1,
    "phish": 1,
    "bad": 1,
    "defacement": 1,
    "malware": 1,
}

# Basic regex to identify URL-like strings acceptable for offline URL feature extraction.
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_BARE_HOST_RE = re.compile(
    r"^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,}(?:[:/?#].*)?$"
)


def load_raw_csv(csv_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load a raw CSV dataset and return basic schema inspection metadata."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    schema = {
        "file_path": str(path),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "raw_row_count": int(len(df)),
        "raw_column_count": int(len(df.columns)),
        "raw_columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values_per_col": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
        },
    }
    return df, schema


def normalize_url_string(value: object) -> str:
    """Carefully normalize a raw URL string without altering its meaningful components."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    # Strip invisible zero-width chars / BOM that occasionally appear in scraped CSVs.
    text = text.replace("\ufeff", "").replace("\u200b", "").strip()
    return text


def _canonical_dedupe_key(url: str) -> str:
    """Create a canonical key so scheme/host casing or trailing slashes dedupe cleanly."""
    candidate = url if _SCHEME_RE.match(url) else f"http://{url}"
    try:
        parts = urlsplit(candidate)
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower()
        path = parts.path.rstrip("/") or "/"
        query = parts.query
        fragment = parts.fragment
        return f"{scheme}://{netloc}{path}?{query}#{fragment}"
    except ValueError:
        return url.lower()


def is_valid_dataset_url(url: str) -> bool:
    """Return True if a string is a syntactically usable URL for ML URL feature extraction."""
    if not url or len(url) < 4:
        return False
    if any(ch.isspace() for ch in url):
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False

    lower = url.lower()
    if lower.startswith(("javascript:", "data:", "vbscript:", "mailto:", "tel:", "file:")):
        return False

    has_http_scheme = lower.startswith(("http://", "https://"))
    if not has_http_scheme and not _BARE_HOST_RE.match(url):
        return False

    candidate = url if has_http_scheme else f"http://{url}"
    try:
        parsed = urlsplit(candidate)
        _ = parsed.port  # Validates numeric port range.
    except ValueError:
        return False

    host = (parsed.hostname or "").strip()
    if not host or "." not in host:
        return False

    return True


def convert_label(
    value: object,
    label_mapping: Optional[Dict[object, int]] = None,
) -> Optional[int]:
    """Convert a raw label value into the project convention (0 = Benign, 1 = Phishing).

    Returns None when the label value is missing or unrecognized.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    # Explicit user-provided mapping takes priority (e.g., PhiUSIIL {1: 0, 0: 1}).
    if label_mapping is not None:
        if value in label_mapping:
            return int(label_mapping[value])
        # Handle float-represented ints (e.g., 1.0 -> 1) or stringified numbers ("1").
        str_val = str(value).strip()
        if str_val in label_mapping:
            return int(label_mapping[str_val])
        try:
            int_val = int(float(str_val))
            if int_val in label_mapping:
                return int(label_mapping[int_val])
        except ValueError:
            pass
        return None

    # Default direct integer check (only when dataset already uses 0=Benign, 1=Phishing).
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return int(value)

    str_val = str(value).strip().lower()
    if str_val in ("0", "0.0"):
        return 0
    if str_val in ("1", "1.0"):
        return 1
    if str_val in _STRING_LABEL_MAP:
        return _STRING_LABEL_MAP[str_val]
    return None


def clean_url_dataset(
    df: pd.DataFrame,
    url_col: str,
    label_col: str,
    label_mapping: Optional[Dict[object, int]] = None,
    source_name: str = "unknown",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean, validate, normalize, and deduplicate a raw URL dataset.

    Args:
        df: Raw loaded pandas DataFrame.
        url_col: Name of the column containing URL strings.
        label_col: Name of the column containing class labels.
        label_mapping: Explicit mapping from raw label values to {0, 1}
            where 0 = Benign and 1 = Phishing.
        source_name: Human-readable dataset source label recorded in the report.

    Returns:
        Tuple of (cleaned_df, cleaning_report_dict).
    """
    if df.empty:
        return pd.DataFrame(columns=["url", "label", "label_name", "source"]), {
            "source_name": source_name,
            "raw_rows": 0,
            "missing_url_rows": 0,
            "missing_label_rows": 0,
            "invalid_label_rows": 0,
            "invalid_url_rows": 0,
            "conflicting_label_urls_removed": 0,
            "duplicate_rows_removed": 0,
            "cleaned_rows": 0,
            "benign_count": 0,
            "phishing_count": 0,
        }

    missing_cols = [c for c in (url_col, label_col) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {missing_cols}")

    raw_rows = int(len(df))
    work = df[[url_col, label_col]].copy()
    work.rename(columns={url_col: "raw_url", label_col: "raw_label"}, inplace=True)

    # 1. Missing URLs & Labels
    missing_url_mask = work["raw_url"].isna() | (work["raw_url"].astype(str).str.strip() == "")
    missing_url_rows = int(missing_url_mask.sum())
    work = work.loc[~missing_url_mask].copy()

    missing_label_mask = work["raw_label"].isna() | (work["raw_label"].astype(str).str.strip() == "")
    missing_label_rows = int(missing_label_mask.sum())
    work = work.loc[~missing_label_mask].copy()

    # 2. Label Validation & Conversion (strictly explicit — never silently guessed!)
    work["label"] = work["raw_label"].apply(lambda v: convert_label(v, label_mapping))
    invalid_label_mask = work["label"].isna()
    invalid_label_rows = int(invalid_label_mask.sum())
    work = work.loc[~invalid_label_mask].copy()
    work["label"] = work["label"].astype(int)

    # 3. URL Normalization & Syntax Validity Filtering
    work["url"] = work["raw_url"].apply(normalize_url_string)
    valid_url_mask = work["url"].apply(is_valid_dataset_url)
    invalid_url_rows = int((~valid_url_mask).sum())
    work = work.loc[valid_url_mask].copy()

    # 4. Canonical Deduplication (also drops URLs with conflicting labels to avoid label noise).
    work["dedupe_key"] = work["url"].apply(_canonical_dedupe_key)
    label_nunique = work.groupby("dedupe_key")["label"].nunique()
    conflicting_keys = set(label_nunique[label_nunique > 1].index)
    conflicting_rows_removed = 0
    if conflicting_keys:
        conflict_mask = work["dedupe_key"].isin(conflicting_keys)
        conflicting_rows_removed = int(conflict_mask.sum())
        work = work.loc[~conflict_mask].copy()

    before_dedupe = len(work)
    work = work.drop_duplicates(subset=["dedupe_key"], keep="first").copy()
    duplicate_rows_removed = int(before_dedupe - len(work))

    work["label_name"] = work["label"].map({0: "Benign", 1: "Phishing"})
    work["source"] = source_name

    cleaned_df = work[["url", "label", "label_name", "source"]].reset_index(drop=True)
    benign_count = int((cleaned_df["label"] == 0).sum())
    phishing_count = int((cleaned_df["label"] == 1).sum())

    report = {
        "source_name": source_name,
        "raw_rows": raw_rows,
        "missing_url_rows": missing_url_rows,
        "missing_label_rows": missing_label_rows,
        "invalid_label_rows": invalid_label_rows,
        "invalid_url_rows": invalid_url_rows,
        "conflicting_label_urls_removed": conflicting_rows_removed,
        "duplicate_rows_removed": duplicate_rows_removed,
        "cleaned_rows": int(len(cleaned_df)),
        "benign_count": benign_count,
        "phishing_count": phishing_count,
    }
    return cleaned_df, report


def extract_features_dataframe(
    cleaned_df: pd.DataFrame,
    progress_every: int = 0,
) -> pd.DataFrame:
    """Reuse Day 2's ``extract_url_features`` to build an ML-ready feature DataFrame.

    Preserves ``url``, ``label``, ``label_name``, and ``source`` alongside every
    numeric and categorical feature produced by Day 2's extractor.
    """
    if cleaned_df.empty:
        cols = ["url", "label", "label_name", "source"] + NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
        return pd.DataFrame(columns=cols)

    records: List[Dict[str, object]] = []
    total = len(cleaned_df)

    for idx, row in enumerate(cleaned_df.itertuples(index=False), start=1):
        url_str = str(row.url)
        feat = extract_url_features(url_str)
        basic = feat.get("basic_features") or {}
        sec = feat.get("security_features") or {}
        dom = feat.get("domain_features") or {}
        brand = dom.get("brand_impersonation") or {}

        record: Dict[str, object] = {
            "url": url_str,
            "label": int(row.label),
            "label_name": str(getattr(row, "label_name", "Phishing" if int(row.label) == 1 else "Benign")),
            "source": str(getattr(row, "source", "unknown")),
            "is_parseable": int(bool(feat.get("is_parseable", False))),
            "url_length": int(basic.get("url_length", len(url_str))),
            "domain_length": int(basic.get("domain_length", 0)),
            "subdomain_count": int(basic.get("subdomain_count", 0)),
            "dot_count": int(basic.get("dot_count", 0)),
            "hyphen_count": int(basic.get("hyphen_count", 0)),
            "total_hyphen_count": int(basic.get("total_hyphen_count", 0)),
            "digit_count": int(basic.get("digit_count", 0)),
            "domain_digit_count": int(basic.get("domain_digit_count", 0)),
            "special_char_count": int(basic.get("special_char_count", 0)),
            "path_segment_count": int(basic.get("path_segment_count", 0)),
            "query_param_count": int(basic.get("query_param_count", 0)),
            "has_fragment": int(bool(basic.get("has_fragment", False))),
            "uses_https": int(bool(sec.get("uses_https", False))),
            "assumed_scheme": int(bool(sec.get("assumed_scheme", False))),
            "is_ip_address": int(bool(sec.get("is_ip_address", False))),
            "has_at_symbol": int(bool(sec.get("has_at_symbol", False))),
            "at_in_authority": int(bool(sec.get("at_in_authority", False))),
            "has_suspicious_encoding": int(bool(sec.get("has_suspicious_encoding", False))),
            "percent_encoded_count": int(sec.get("percent_encoded_count", 0)),
            "is_punycode": int(bool(sec.get("is_punycode", False))),
            "has_suspicious_domain_pattern": int(bool(sec.get("has_suspicious_domain_pattern", False))),
            "domain_entropy": float(sec.get("domain_entropy", 0.0)),
            "uses_non_standard_port": int(bool(sec.get("uses_non_standard_port", False))),
            "is_shortener": int(bool(sec.get("is_shortener", False))),
            "keyword_count": int(sec.get("keyword_count", 0)),
            "has_double_slash_in_path": int(bool(sec.get("has_double_slash_in_path", False))),
            "has_whitespace_or_control": int(bool(sec.get("has_whitespace_or_control", False))),
            "is_private_or_local": int(bool(dom.get("is_private_or_local", False))),
            "brand_impersonation_detected": int(bool(brand.get("detected", False))),
            "scheme": str(sec.get("scheme") or "unknown"),
            "public_suffix": str(dom.get("public_suffix") or "none"),
        }
        records.append(record)

        if progress_every and idx % progress_every == 0:
            print(f"  Extracted features: {idx:,} / {total:,}")

    return pd.DataFrame.from_records(records)


def split_train_test(
    featured_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Create a reproducible, stratified train-test split with zero duplicate URL leakage.

    Also fits a ``StandardScaler`` strictly on training numeric features ONLY
    to record leak-free normalization statistics for Day 4 modeling.
    """
    if featured_df.empty:
        raise ValueError("Cannot split an empty dataset.")

    # Defensive deduplication by canonical URL key before splitting.
    keys = featured_df["url"].apply(_canonical_dedupe_key)
    deduped = featured_df.loc[~keys.duplicated(keep="first")].copy().reset_index(drop=True)

    y = deduped["label"].astype(int)
    can_stratify = y.nunique() > 1 and int(y.value_counts().min()) >= 2

    train_df, test_df = train_test_split(
        deduped,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Verify zero canonical URL overlap between train and test.
    train_keys = set(train_df["url"].apply(_canonical_dedupe_key))
    test_keys = set(test_df["url"].apply(_canonical_dedupe_key))
    overlap = len(train_keys.intersection(test_keys))
    if overlap > 0:
        raise RuntimeError(f"Duplicate URL leakage detected between train and test: {overlap}")

    # Fit scaler strictly on training set numeric features only (NO test leakage).
    scaler_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c in train_df.columns]
    scaler = StandardScaler()
    scaler.fit(train_df[scaler_cols].astype(float))
    scaler_params = {
        "fitted_on": "train_only",
        "feature_columns": scaler_cols,
        "mean": [round(float(m), 6) for m in scaler.mean_],
        "scale": [round(float(s), 6) for s in scaler.scale_],
    }

    split_info: Dict[str, object] = {
        "split_method": "stratified" if can_stratify else "random_non_stratified",
        "test_size": test_size,
        "train_size": round(1.0 - test_size, 4),
        "random_state": random_state,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_benign": int((train_df["label"] == 0).sum()),
        "train_phishing": int((train_df["label"] == 1).sum()),
        "test_benign": int((test_df["label"] == 0).sum()),
        "test_phishing": int((test_df["label"] == 1).sum()),
        "train_phishing_ratio": round(float((train_df["label"] == 1).mean()), 4),
        "test_phishing_ratio": round(float((test_df["label"] == 1).mean()), 4),
        "duplicate_overlap_count": overlap,
        "scaler_params": scaler_params,
    }
    return train_df, test_df, split_info


def save_pipeline_summary(
    output_path: str | Path,
    summary_data: Dict[str, object],
) -> None:
    """Persist structured JSON dataset metadata used by reports and the Flask dashboard."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_data["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary_data, fh, indent=2)
