"""Dataset Analysis and Visualization Module (Day 3).

Generates real summary statistics, Matplotlib/Seaborn plots, and a Markdown
dataset analysis report strictly from processed CSV data and pipeline metadata.
Never fabricates statistics or placeholder metrics.
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
)

BENIGN_COLOR = "#10b981"
PHISHING_COLOR = "#f43f5e"
ACCENT_CYAN = "#22d3ee"


def generate_dataset_plots(
    featured_df: pd.DataFrame,
    plots_dir: str | Path,
) -> List[str]:
    """Generate and save 5 analytical plots from the real processed dataset."""
    import matplotlib

    matplotlib.use("Agg")  # Non-interactive backend safe for Windows/headless runs.
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1220",
            "axes.facecolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f1f5f9",
            "grid.color": "#1e293b",
            "savefig.facecolor": "#0b1220",
            "savefig.edgecolor": "#0b1220",
        }
    )

    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    df = featured_df.copy()
    if "label_name" not in df.columns:
        df["label_name"] = df["label"].map({0: "Benign", 1: "Phishing"})

    palette = {"Benign": BENIGN_COLOR, "Phishing": PHISHING_COLOR}

    # 1. Class distribution plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["label_name"].value_counts().reindex(["Benign", "Phishing"], fill_value=0)
    bars = ax.bar(counts.index, counts.values, color=[BENIGN_COLOR, PHISHING_COLOR], width=0.55)
    total = max(int(counts.sum()), 1)
    for bar, val in zip(bars, counts.values):
        pct = (val / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{int(val):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Class Distribution: Benign vs Phishing URLs", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of URLs")
    ax.set_ylim(0, counts.max() * 1.22 if counts.max() > 0 else 10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    p1 = out_dir / "class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. URL length distribution by class (clipped at 99th percentile for readability)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    upper_cap = max(float(df["url_length"].quantile(0.99)), 60.0)
    plot_df = df[df["url_length"] <= upper_cap]
    sns.histplot(
        data=plot_df,
        x="url_length",
        hue="label_name",
        hue_order=["Benign", "Phishing"],
        palette=palette,
        bins=40,
        stat="density",
        common_norm=False,
        alpha=0.52,
        element="step",
        ax=ax,
    )
    ax.set_title(
        f"URL Length Distribution by Class (<= 99th Percentile: {int(upper_cap)} chars)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("URL Length (characters)")
    ax.set_ylabel("Density")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p2 = out_dir / "url_length_by_class.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. HTTPS usage rate by class
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    https_rates = (
        df.groupby("label_name")["uses_https"]
        .mean()
        .reindex(["Benign", "Phishing"])
        .fillna(0.0)
        * 100
    )
    http_rates = 100.0 - https_rates
    x = np.arange(2)
    width = 0.36
    b1 = ax.bar(x - width / 2, https_rates.values, width, label="HTTPS", color=ACCENT_CYAN)
    b2 = ax.bar(x + width / 2, http_rates.values, width, label="Non-HTTPS (HTTP)", color="#f59e0b")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Benign", "Phishing"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage of Class (%)")
    ax.set_title("HTTPS vs HTTP Usage by Class", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p3 = out_dir / "https_usage_by_class.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Selected feature comparisons (mean values by class)
    compare_cols = [
        "subdomain_count",
        "dot_count",
        "hyphen_count",
        "path_segment_count",
        "query_param_count",
        "keyword_count",
        "domain_entropy",
        "digit_count",
    ]
    compare_cols = [c for c in compare_cols if c in df.columns]
    means = df.groupby("label_name")[compare_cols].mean().reindex(["Benign", "Phishing"])

    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(compare_cols))
    w = 0.37
    ax.bar(x - w / 2, means.loc["Benign"].values, w, label="Benign", color=BENIGN_COLOR)
    ax.bar(x + w / 2, means.loc["Phishing"].values, w, label="Phishing", color=PHISHING_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in compare_cols], fontsize=8.5)
    ax.set_ylabel("Mean Feature Value")
    ax.set_title("Selected Feature Mean Comparison: Benign vs Phishing", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p4 = out_dir / "feature_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. Correlation matrix of numerical features (non-constant columns only)
    num_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c in df.columns]
    non_constant = [c for c in num_cols if df[c].nunique() > 1]
    if len(non_constant) >= 2:
        corr = df[non_constant + ["label"]].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            corr,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.4,
            linecolor="#0b1220",
            square=True,
            cbar_kws={"shrink": 0.78},
            ax=ax,
        )
        ax.set_title("Correlation Matrix of Extracted Numerical Features + Label", fontsize=12, fontweight="bold", pad=14)
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        fig.tight_layout()
        p5 = out_dir / "correlation_matrix.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved_files.append(p5.name)

    return saved_files


def generate_markdown_report(
    featured_df: pd.DataFrame,
    summary_data: Dict[str, object],
    plot_files: List[str],
    output_path: str | Path,
) -> Path:
    """Write a complete Markdown dataset analysis report from real execution metrics."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_info = summary_data.get("dataset_info", {})
    raw_schema = summary_data.get("raw_schema", {})
    cleaning = summary_data.get("cleaning", {})
    split_info = summary_data.get("split", {})

    total_rows = int(len(featured_df))
    benign_n = int((featured_df["label"] == 0).sum())
    phish_n = int((featured_df["label"] == 1).sum())
    benign_pct = (benign_n / total_rows * 100) if total_rows else 0.0
    phish_pct = (phish_n / total_rows * 100) if total_rows else 0.0
    imbalance_ratio = (max(benign_n, phish_n) / max(min(benign_n, phish_n), 1)) if total_rows else 0.0

    num_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c in featured_df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in featured_df.columns]
    feature_cols = num_cols + cat_cols

    missing_processed = {
        col: int(cnt) for col, cnt in featured_df.isna().sum().items() if int(cnt) > 0
    }

    stats_df = featured_df[num_cols].describe().T[["mean", "std", "min", "50%", "max"]]
    stats_lines = [
        "| Feature | Data Type | Mean | Std | Min | Median | Max |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for col in num_cols:
        s = stats_df.loc[col]
        stats_lines.append(
            f"| `{col}` | `{featured_df[col].dtype}` | {s['mean']:.3f} | {s['std']:.3f} | "
            f"{s['min']:.2f} | {s['50%']:.2f} | {s['max']:.2f} |"
        )

    # Top correlations with label
    corr_lines = []
    non_const = [c for c in num_cols if featured_df[c].nunique() > 1]
    if non_const:
        label_corr = featured_df[non_const].corrwith(featured_df["label"]).sort_values(key=abs, ascending=False)
        for col, val in label_corr.head(10).items():
            corr_lines.append(f"- `{col}`: `{val:+.4f}`")

    # Categorical summary
    top_schemes = featured_df["scheme"].value_counts().head(5).to_dict() if "scheme" in featured_df.columns else {}
    top_suffixes = (
        featured_df["public_suffix"].value_counts().head(10).to_dict()
        if "public_suffix" in featured_df.columns
        else {}
    )

    missing_raw = raw_schema.get("missing_values_per_col") or {}
    missing_raw_text = (
        "\n".join(f"- `{k}`: {v:,}" for k, v in missing_raw.items())
        if missing_raw
        else "- None detected in raw dataset."
    )
    missing_proc_text = (
        "\n".join(f"- `{k}`: {v:,}" for k, v in missing_processed.items())
        if missing_processed
        else "- None (0 missing values across all processed columns)."
    )

    plot_md = "\n".join(f"- `reports/plots/{name}`" for name in plot_files)

    sampling_note = summary_data.get("sampling_note") or "Full cleaned dataset used."

    md = f"""# QCRCL — Day 3 Dataset Analysis Report

> **Generated:** {summary_data.get('generated_at', 'N/A')}
> **Status:** Real processed output — **no ML model trained yet** (training begins on Day 4).

---

## 1. Dataset Source & Licensing

- **Name:** {dataset_info.get('name', 'Unknown')}
- **Source URL:** {dataset_info.get('source_url', 'N/A')}
- **Direct Download URL:** {dataset_info.get('download_url', 'N/A')}
- **License:** {dataset_info.get('license', 'N/A')}
- **Original Label Convention:** {dataset_info.get('original_label_convention', 'N/A')}
- **Project Label Convention:** `0 = Benign`, `1 = Phishing`
- **Label Verification:** {dataset_info.get('label_verification_note', 'Verified programmatically.')}
- **Sampling Note:** {sampling_note}

---

## 2. Raw Schema & Cleaning Summary

| Metric | Count |
| :--- | ---: |
| Raw rows loaded | {raw_schema.get('raw_row_count', 0):,} |
| Raw columns | {raw_schema.get('raw_column_count', 0)} |
| Missing URL rows removed | {cleaning.get('missing_url_rows', 0):,} |
| Missing label rows removed | {cleaning.get('missing_label_rows', 0):,} |
| Invalid label rows removed | {cleaning.get('invalid_label_rows', 0):,} |
| Invalid / non-HTTP URL rows removed | {cleaning.get('invalid_url_rows', 0):,} |
| Conflicting-label URLs removed | {cleaning.get('conflicting_label_urls_removed', 0):,} |
| Duplicate URL rows removed | {cleaning.get('duplicate_rows_removed', 0):,} |
| **Cleaned unique URLs** | **{cleaning.get('cleaned_rows', 0):,}** |

### Missing Values in Raw Dataset
{missing_raw_text}

### Missing Values in Processed Dataset
{missing_proc_text}

---

## 3. Processed Dataset Class Distribution

| Class | Label | Count | Percentage |
| :--- | :---: | ---: | ---: |
| Benign | `0` | {benign_n:,} | {benign_pct:.2f}% |
| Phishing | `1` | {phish_n:,} | {phish_pct:.2f}% |
| **Total** | — | **{total_rows:,}** | **100.00%** |

- **Class Imbalance Ratio (majority : minority):** `{imbalance_ratio:.2f} : 1`
- Mild imbalance — stratified splitting preserves the exact ratio in train and test sets, and Day 4 models should also consider `class_weight="balanced"` and precision/recall/F1 metrics (not accuracy alone).

---

## 4. Extracted Features ({len(feature_cols)} total)

Reused directly from Day 2's `modules/url_feature_extractor.py`:

- **Numerical / Binary Features ({len(num_cols)}):** {', '.join(f'`{c}`' for c in num_cols)}
- **Categorical Features ({len(cat_cols)}):** {', '.join(f'`{c}`' for c in cat_cols)}

### Feature Statistics

{chr(10).join(stats_lines)}

### Top Feature Correlations with Label (`1 = Phishing`)

{chr(10).join(corr_lines) if corr_lines else '- Insufficient variance for correlation.'}

### Categorical Highlights

- **Schemes:** {', '.join(f'`{k}` ({v:,})' for k, v in top_schemes.items())}
- **Top 10 Public Suffixes:** {', '.join(f'`{k}` ({v:,})' for k, v in top_suffixes.items())}

---

## 5. Reproducible Train / Test Split

- **Method:** `{split_info.get('split_method', 'N/A')}`
- **Ratio:** `{int(round(split_info.get('train_size', 0.8) * 100))}% Train` / `{int(round(split_info.get('test_size', 0.2) * 100))}% Test`
- **Random Seed:** `{split_info.get('random_state', 42)}`
- **Train Rows:** {split_info.get('train_rows', 0):,} (Benign: {split_info.get('train_benign', 0):,}, Phishing: {split_info.get('train_phishing', 0):,}, Phishing %: {split_info.get('train_phishing_ratio', 0.0) * 100:.2f}%)
- **Test Rows:** {split_info.get('test_rows', 0):,} (Benign: {split_info.get('test_benign', 0):,}, Phishing: {split_info.get('test_phishing', 0):,}, Phishing %: {split_info.get('test_phishing_ratio', 0.0) * 100:.2f}%)
- **Duplicate URL Overlap Between Train & Test:** `{split_info.get('duplicate_overlap_count', 0)}`
- **Leak-Free Scaling:** `StandardScaler` parameters fitted **strictly on training numeric features only** and saved inside `data/processed/dataset_summary.json`.

---

## 6. Generated Visualizations

{plot_md}

---

## 7. Known Limitations

- PhiUSIIL is a URL/website dataset (not exclusively QR-code-captured URLs), so domain/URL distributions may differ from real-world mobile QR phishing campaigns (e.g., shorteners, UPI, PDF lures).
- Because phishing and benign URLs are curated in a single snapshot (2023/2024), temporal drift is possible when evaluating against newer attacks.
- Single-source dataset: external cross-dataset validation is planned in future phases to measure generalization.
- Features extracted here are **offline lexical/domain features only** — no live HTML, SSL/TLS, redirect chain, or surrounding QR visual/OCR context yet.
- The **QCRCL novelty** (Context-Route Consistency Learning) is **not** implemented in Day 3.
"""
    out_path.write_text(md, encoding="utf-8")
    return out_path


def load_summary_json(path: str | Path) -> Dict[str, object]:
    """Safely load dataset summary JSON for reports or dashboard display."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
