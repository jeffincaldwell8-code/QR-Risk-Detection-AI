"""Machine Learning Training & Evaluation Module (Day 4).

Trains, compares, evaluates, and saves reproducible baseline phishing URL
classifiers using the prepared Day 3 dataset (``data/train/train_features.csv``
and ``data/test/test_features.csv``).

Key safeguards:
    - Never uses ``url``, ``label_name``, or ``source`` as model inputs (no ID leakage).
    - Checks canonical URL overlap between train and test sets.
    - Wraps all preprocessing (scaling / encoding) inside ``scikit-learn`` Pipelines
      fitted strictly on training data ONLY.
    - Reports held-out test Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, FNR,
      confusion matrix, training time, and inference latency.
    - Runs a diagnostic ``uses_https``/``scheme`` ablation to expose HTTPS shortcut bias.
    - Note: This is the Day 4 **baseline** classifier — NOT the final QCRCL novelty.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    _canonical_dedupe_key,
)

MODEL_VERSION = "1.0.0-day4-baseline"
RANDOM_STATE = 42
FEATURE_COLUMNS: List[str] = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
FORBIDDEN_INPUT_COLUMNS = {"url", "label", "label_name", "source"}


def load_and_validate_splits(
    train_csv: str | Path,
    test_csv: str | Path,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, Dict[str, object]]:
    """Load Day 3 train/test CSVs and verify schema, labels, and zero leakage."""
    train_path = Path(train_csv)
    test_path = Path(test_csv)
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    train_df = pd.read_csv(train_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)

    if train_df.empty or test_df.empty:
        raise ValueError("Train or test dataset is empty.")

    required_cols = set(FEATURE_COLUMNS + ["label"])
    missing_train = sorted(required_cols - set(train_df.columns))
    missing_test = sorted(required_cols - set(test_df.columns))
    if missing_train:
        raise ValueError(f"Training CSV is missing required columns: {missing_train}")
    if missing_test:
        raise ValueError(f"Test CSV is missing required columns: {missing_test}")

    train_labels = set(train_df["label"].dropna().unique().tolist())
    test_labels = set(test_df["label"].dropna().unique().tolist())
    if not train_labels.issubset({0, 1}) or not test_labels.issubset({0, 1}):
        raise ValueError(
            f"Unexpected label values detected (train={train_labels}, test={test_labels}). Expected {{0, 1}}."
        )

    # Verify zero canonical URL duplicate leakage between train and test.
    overlap_count = 0
    if "url" in train_df.columns and "url" in test_df.columns:
        train_keys = set(train_df["url"].astype(str).apply(_canonical_dedupe_key))
        test_keys = set(test_df["url"].astype(str).apply(_canonical_dedupe_key))
        overlap_count = len(train_keys.intersection(test_keys))
        if overlap_count > 0:
            raise RuntimeError(
                f"Duplicate URL leakage detected between train and test sets: {overlap_count} overlapping URLs."
            )

    # Build strict X / y matrices (excluding url, label, label_name, source).
    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["label"].astype(int).copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["label"].astype(int).copy()

    # Defensive fill for any unexpected missing categorical values.
    for cat_col in CATEGORICAL_FEATURE_COLUMNS:
        X_train[cat_col] = X_train[cat_col].fillna("none").astype(str)
        X_test[cat_col] = X_test[cat_col].fillna("none").astype(str)

    for num_col in NUMERIC_FEATURE_COLUMNS:
        X_train[num_col] = pd.to_numeric(X_train[num_col], errors="coerce").fillna(0.0)
        X_test[num_col] = pd.to_numeric(X_test[num_col], errors="coerce").fillna(0.0)

    info = {
        "train_csv": str(train_path),
        "test_csv": str(test_path),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_benign": int((y_train == 0).sum()),
        "train_phishing": int((y_train == 1).sum()),
        "test_benign": int((y_test == 0).sum()),
        "test_phishing": int((y_test == 1).sum()),
        "duplicate_overlap_count": overlap_count,
        "feature_count": len(FEATURE_COLUMNS),
    }
    return X_train, y_train, X_test, y_test, info


def build_candidate_pipelines(
    numeric_cols: List[str] | None = None,
    categorical_cols: List[str] | None = None,
    random_state: int = RANDOM_STATE,
    fast_mode: bool = False,
) -> Dict[str, Pipeline]:
    """Construct baseline scikit-learn Pipelines with train-only preprocessing."""
    num_cols = list(numeric_cols if numeric_cols is not None else NUMERIC_FEATURE_COLUMNS)
    cat_cols = list(categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURE_COLUMNS)

    # 1. Logistic Regression (scaled numeric + one-hot categorical)
    lr_transformers = [("num", StandardScaler(), num_cols)]
    if cat_cols:
        lr_transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True),
                cat_cols,
            )
        )
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=lr_transformers)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    # 2. Random Forest Classifier (numeric pass-through + compact one-hot categorical)
    rf_transformers = [("num", "passthrough", num_cols)]
    if cat_cols:
        rf_transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=300, sparse_output=False),
                cat_cols,
            )
        )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=rf_transformers)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=40 if fast_mode else 120,
                    max_depth=14 if fast_mode else 18,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )

    # 3. HistGradientBoosting Classifier (fast, accurate gradient boosting with ordinal cats)
    hgb_transformers = [("num", "passthrough", num_cols)]
    cat_indices: List[int] | None = None
    if cat_cols:
        hgb_transformers.append(
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=150,
                ),
                cat_cols,
            )
        )
        cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

    hgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=hgb_transformers)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=50 if fast_mode else 150,
                    learning_rate=0.08,
                    max_depth=8,
                    categorical_features=cat_indices,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": lr_pipeline,
        "Random Forest": rf_pipeline,
        "HistGradientBoosting": hgb_pipeline,
    }


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> List[Dict[str, object]]:
    """Extract interpretable feature importances or coefficients when supported."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        feature_names = list(preprocessor.get_feature_names_out())

        if hasattr(clf, "feature_importances_"):
            raw_vals = clf.feature_importances_
            kind = "gini_importance"
        elif hasattr(clf, "coef_"):
            raw_vals = np.abs(clf.coef_[0])
            kind = "abs_coefficient"
        else:
            return []

        pairs = sorted(zip(feature_names, raw_vals), key=lambda x: float(x[1]), reverse=True)
        return [
            {
                "feature": name.replace("num__", "").replace("cat__", ""),
                "value": round(float(val), 5),
                "kind": kind,
            }
            for name, val in pairs[:top_n]
        ]
    except Exception:
        return []


def evaluate_pipeline(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    train_time_seconds: float,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Evaluate a fitted pipeline on the held-out test set."""
    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    pred_elapsed = time.perf_counter() - t0
    ms_per_1k = (pred_elapsed / max(len(X_test), 1)) * 1000.0 * 1000.0

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    if hasattr(pipeline, "predict_proba") and y_test.nunique() > 1:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = round(float(roc_auc_score(y_test, y_proba)), 5)
        pr_auc = round(float(average_precision_score(y_test, y_proba)), 5)

    cls_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Benign (0)", "Phishing (1)"],
        output_dict=True,
        zero_division=0,
    )

    metrics: Dict[str, object] = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 5),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 5),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": round(float(fpr), 5),
        "false_negative_rate": round(float(fnr), 5),
        "train_time_seconds": round(float(train_time_seconds), 3),
        "inference_ms_per_1k": round(float(ms_per_1k), 3),
        "classification_report": cls_report,
        "top_features": _extract_feature_importance(pipeline, top_n=12),
    }
    return metrics, cm


def select_best_model(
    results: Dict[str, Dict[str, object]],
) -> Tuple[str, str]:
    """Select the best baseline model balancing F1, phishing recall, FPR, and precision.

    Uses a transparent composite score rather than optimizing accuracy alone:
        0.40 * F1 + 0.30 * Recall + 0.20 * Precision + 0.10 * (1 - FPR)
    """
    best_name = ""
    best_score = -1.0
    for name, m in results.items():
        composite = (
            0.40 * float(m["f1_score"])
            + 0.30 * float(m["recall"])
            + 0.20 * float(m["precision"])
            + 0.10 * (1.0 - float(m["false_positive_rate"]))
        )
        if composite > best_score:
            best_score = composite
            best_name = name

    chosen = results[best_name]
    reason = (
        f"Selected '{best_name}' using the multi-criteria baseline score "
        f"(0.40*F1 + 0.30*Recall + 0.20*Precision + 0.10*(1-FPR) = {best_score:.4f}). "
        f"On the held-out test set it achieved Phishing Recall={chosen['recall']:.4f}, "
        f"Precision={chosen['precision']:.4f}, F1={chosen['f1_score']:.4f}, "
        f"FPR={chosen['false_positive_rate']:.4f}, ROC-AUC={chosen['roc_auc']}, "
        f"and inference speed={chosen['inference_ms_per_1k']:.2f} ms per 1,000 URLs."
    )
    return best_name, reason


def run_https_ablation(
    selected_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = RANDOM_STATE,
    fast_mode: bool = False,
) -> Dict[str, object]:
    """Train the same model family WITHOUT ``uses_https`` or ``scheme`` to measure HTTPS bias."""
    ablation_num = [c for c in NUMERIC_FEATURE_COLUMNS if c != "uses_https"]
    ablation_cat = [c for c in CATEGORICAL_FEATURE_COLUMNS if c != "scheme"]

    pipelines = build_candidate_pipelines(
        numeric_cols=ablation_num,
        categorical_cols=ablation_cat,
        random_state=random_state,
        fast_mode=fast_mode,
    )
    pipe = pipelines[selected_model_name]

    X_tr_ab = X_train[ablation_num + ablation_cat].copy()
    X_te_ab = X_test[ablation_num + ablation_cat].copy()

    t0 = time.perf_counter()
    pipe.fit(X_tr_ab, y_train)
    train_secs = time.perf_counter() - t0

    metrics, _ = evaluate_pipeline(
        f"{selected_model_name} (No HTTPS/Scheme)",
        pipe,
        X_te_ab,
        y_test,
        train_secs,
    )
    return {
        "model_name": metrics["model_name"],
        "dropped_features": ["uses_https", "scheme"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
        "false_positive_rate": metrics["false_positive_rate"],
        "false_negative_rate": metrics["false_negative_rate"],
    }


def save_model_artifacts(
    pipeline: Pipeline,
    metadata: Dict[str, object],
    models_dir: str | Path,
) -> Tuple[Path, Path]:
    """Save the fitted scikit-learn pipeline and metadata JSON."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "phishing_url_model.pkl"
    metadata_path = out_dir / "model_metadata.json"

    joblib.dump(pipeline, model_path, compress=3)
    metadata["model_file_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 3)
    metadata["saved_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return model_path, metadata_path


def generate_evaluation_plots_and_report(
    results: Dict[str, Dict[str, object]],
    confusion_matrices: Dict[str, np.ndarray],
    selected_model_name: str,
    selection_reason: str,
    split_info: Dict[str, object],
    ablation_metrics: Dict[str, object],
    reports_dir: str | Path,
) -> Dict[str, str]:
    """Create confusion_matrix.png, model_comparison.png, and model_evaluation.md."""
    import matplotlib

    matplotlib.use("Agg")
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

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrix heatmap for the selected model
    cm = confusion_matrices[selected_model_name]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Predicted Benign (0)", "Predicted Phishing (1)"],
        yticklabels=["Actual Benign (0)", "Actual Phishing (1)"],
        cbar=False,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {selected_model_name}\n(Held-Out Test Set: {split_info['test_rows']:,} URLs)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # 2. Model comparison bar chart
    model_names = list(results.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall (Phishing)", "F1-Score", "ROC-AUC"]
    colors = ["#38bdf8", "#22d3ee", "#f43f5e", "#10b981"]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(metric_labels))
    bar_w = 0.24
    offset_start = -(len(model_names) - 1) * bar_w / 2

    for idx, name in enumerate(model_names):
        vals = [float(results[name][k] or 0.0) for k in metric_keys]
        bars = ax.bar(
            x + offset_start + idx * bar_w,
            vals,
            width=bar_w,
            label=name,
            color=colors[idx % len(colors)],
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.01,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Baseline ML Model Comparison (Held-Out Test Set)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    cmp_path = out_dir / "model_comparison.png"
    fig.savefig(cmp_path, dpi=150)
    plt.close(fig)

    # 3. Markdown report
    table_lines = [
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Infer (ms/1k) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        marker = " *(selected)*" if name == selected_model_name else ""
        table_lines.append(
            f"| {name}{marker} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1_score']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['pr_auc']:.4f} | {m['false_positive_rate']:.4f} | "
            f"{m['false_negative_rate']:.4f} | {m['train_time_seconds']:.2f} | "
            f"{m['inference_ms_per_1k']:.2f} |"
        )

    sel = results[selected_model_name]
    sel_cm = sel["confusion_matrix"]

    top_feat_lines = (
        "\n".join(
            f"- `{item['feature']}`: `{item['value']:.5f}` ({item['kind']})"
            for item in sel.get("top_features", [])
        )
        or "- Feature importances not available for this model type."
    )

    report_md = f"""# QCRCL — Day 4 Baseline ML Model Evaluation Report

> **Model Version:** `{MODEL_VERSION}`
> **Status:** Baseline URL classifier only — **NOT the final QCRCL research novelty**.

---

## 1. Dataset & Split Verification

- **Source:** PhiUSIIL Phishing URL Dataset (UCI ID `967`, CC BY 4.0)
- **Label Convention:** `0 = Benign`, `1 = Phishing`
- **Training Set:** `{split_info['train_rows']:,}` rows (`{split_info['train_benign']:,}` Benign, `{split_info['train_phishing']:,}` Phishing)
- **Held-Out Test Set:** `{split_info['test_rows']:,}` rows (`{split_info['test_benign']:,}` Benign, `{split_info['test_phishing']:,}` Phishing)
- **Duplicate Canonical URL Overlap (Train vs Test):** `{split_info['duplicate_overlap_count']}`
- **Input Features:** `{split_info['feature_count']}` (`{len(NUMERIC_FEATURE_COLUMNS)}` numerical/binary + `{len(CATEGORICAL_FEATURE_COLUMNS)}` categorical)
- **Excluded Identifier Columns:** `url`, `label`, `label_name`, `source`
- **Leakage Prevention:** All scaling and encoding steps are wrapped inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects fitted strictly on the training set.

---

## 2. Held-Out Test Set Comparison

{chr(10).join(table_lines)}

### Why Recall and False Positives Matter
- **False Negatives (Missed Phishing):** Missing a malicious QR URL can expose users directly to credential theft, malware, or payment fraud. High **phishing recall** is therefore essential.
- **False Positives (Flagged Benign Sites):** Incorrectly warning users about legitimate websites causes alert fatigue and erodes user trust in the security tool.

---

## 3. Selected Model & Rationale

- **Selected Model:** **{selected_model_name}**
- **Selection Rationale:** {selection_reason}

### Confusion Matrix (`{selected_model_name}`)

| | Predicted Benign (`0`) | Predicted Phishing (`1`) |
| :--- | ---: | ---: |
| **Actual Benign (`0`)** | TN = `{sel_cm['tn']:,}` | FP = `{sel_cm['fp']:,}` |
| **Actual Phishing (`1`)** | FN = `{sel_cm['fn']:,}` | TP = `{sel_cm['tp']:,}` |

### Top Influential Features (`{selected_model_name}`)

{top_feat_lines}

---

## 4. HTTPS Shortcut Bias Ablation Check

Because Day 3 revealed a strong negative correlation (`-0.6172`) between `uses_https` and phishing labels in PhiUSIIL, we trained an ablation copy of **{selected_model_name}** dropping `uses_https` and `scheme`:

| Variant | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | FNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Features ({selected_model_name}) | {sel['accuracy']:.4f} | {sel['precision']:.4f} | {sel['recall']:.4f} | {sel['f1_score']:.4f} | {sel['roc_auc']:.4f} | {sel['false_positive_rate']:.4f} | {sel['false_negative_rate']:.4f} |
| No HTTPS/Scheme ({ablation_metrics['model_name']}) | {ablation_metrics['accuracy']:.4f} | {ablation_metrics['precision']:.4f} | {ablation_metrics['recall']:.4f} | {ablation_metrics['f1_score']:.4f} | {ablation_metrics['roc_auc']:.4f} | {ablation_metrics['false_positive_rate']:.4f} | {ablation_metrics['false_negative_rate']:.4f} |

This gap illustrates how much the baseline relies on transport-scheme signals present in PhiUSIIL — an important limitation since modern phishing URLs frequently deploy HTTPS.

---

## 5. Visualizations

- `reports/confusion_matrix.png`
- `reports/model_comparison.png`

---

## 6. Limitations & Production Caveat

- **Not production-ready:** This is a baseline single-dataset academic experiment.
- **Temporal & source bias:** PhiUSIIL represents a 2023/2024 web URL snapshot, not live mobile QR lures (shorteners, UPI, PDF redirects). Cross-dataset evaluation is recommended in future phases.
- **Offline lexical features only:** Does not inspect live webpage content, redirect chains, TLS certificates, or surrounding QR visual/OCR context.
- **Baseline only:** The proposed **QCRCL** novelty (Context-Route Consistency Learning with mismatch-based training) has **not** been implemented yet and will be benchmarked against this Day 4 baseline.
"""

    report_path = out_dir / "model_evaluation.md"
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "confusion_matrix_png": str(cm_path),
        "model_comparison_png": str(cmp_path),
        "report_md": str(report_path),
    }
