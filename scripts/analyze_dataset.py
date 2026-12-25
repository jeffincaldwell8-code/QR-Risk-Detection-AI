"""CLI script to generate dataset visualizations and Markdown analysis report.

Usage:
    py scripts/analyze_dataset.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_analysis import (
    generate_dataset_plots,
    generate_markdown_report,
    load_summary_json,
)

FEATURED_CSV = PROJECT_ROOT / "data" / "processed" / "featured_urls.csv"
SUMMARY_JSON = PROJECT_ROOT / "data" / "processed" / "dataset_summary.json"
PLOTS_DIR = PROJECT_ROOT / "reports" / "plots"
REPORT_MD = PROJECT_ROOT / "reports" / "dataset_report.md"


def main() -> None:
    if not FEATURED_CSV.exists():
        raise FileNotFoundError(
            f"{FEATURED_CSV} not found. Run 'py scripts/prepare_dataset.py' first."
        )

    print(f"[1/3] Loading processed feature dataset: {FEATURED_CSV}")
    featured_df = pd.read_csv(FEATURED_CSV, low_memory=False)
    summary_data = load_summary_json(SUMMARY_JSON)

    print(f"[2/3] Generating plots into: {PLOTS_DIR}")
    plot_files = generate_dataset_plots(featured_df, PLOTS_DIR)
    for pf in plot_files:
        print(f"      Saved {pf}")

    print(f"[3/3] Writing dataset report: {REPORT_MD}")
    generate_markdown_report(featured_df, summary_data, plot_files, REPORT_MD)
    print("Analysis complete.")


if __name__ == "__main__":
    main()
