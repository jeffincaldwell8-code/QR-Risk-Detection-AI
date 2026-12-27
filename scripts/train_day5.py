"""Day 5 — Train / Validation / Locked-Test Feature Improvement & Model Tuning.

Preserves Day 3 CSVs and backs up the Day 4 model before saving the improved model.
NEVER peeks at the held-out test set during model tuning or candidate selection.

Usage:
    py -u scripts/train_day5.py
"""

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    DAY5_NUMERIC_FEATURE_COLUMNS,
    EXTENDED_NUMERIC_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    _canonical_dedupe_key,
)
from modules.url_feature_extractor import extract_url_features

DAY3_TRAIN_CSV = PROJECT_ROOT / "data" / "train" / "train_features.csv"
DAY3_TEST_CSV = PROJECT_ROOT / "data" / "test" / "test_features.csv"
DAY5_TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "day5_train_features.csv"
DAY5_TEST_CSV = PROJECT_ROOT / "data" / "processed" / "day5_test_features.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_VERSION = "2.0.0-day5-improved"
RANDOM_STATE = 42

DAY4_FEATURES = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
DAY5_FEATURES = EXTENDED_NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


def _extract_day5_df(src_csv: Path, dst_csv: Path) -> pd.DataFrame:
    """Extend an existing Day 3 CSV with the 10 new offline Day 5 features."""
    if dst_csv.exists():
        print(f"      Reusing cached Day 5 feature file: {dst_csv.name}")
        return pd.read_csv(dst_csv, low_memory=False)

    df = pd.read_csv(src_csv, low_memory=False)
    total = len(df)
    print(f"      Extracting Day 5 features for {total:,} rows from {src_csv.name}...")

    extra_rows: List[Dict[str, object]] = []
    for idx, url in enumerate(df["url"].astype(str), start=1):
        feat = extract_url_features(url)
        st = feat.get("structure_features") or {}
        extra_rows.append(
            {
                "path_length": int(st.get("path_length", 0)),
                "query_length": int(st.get("query_length", 0)),
                "url_entropy": float(st.get("url_entropy", 0.0)),
                "domain_digit_ratio": float(st.get("domain_digit_ratio", 0.0)),
                "url_special_char_ratio": float(st.get("url_special_char_ratio", 0.0)),
                "has_suspicious_path_or_query": int(bool(st.get("has_suspicious_path_or_query", False))),
                "has_suspicious_tld": int(bool(st.get("has_suspicious_tld", False))),
                "is_institutional_tld": int(bool(st.get("is_institutional_tld", False))),
                "max_consonant_run": int(st.get("max_consonant_run", 0)),
                "has_www_prefix": int(bool(st.get("has_www_prefix", False))),
            }
        )
        if idx % 50000 == 0:
            print(f"        ...{idx:,} / {total:,}")

    extra_df = pd.DataFrame.from_records(extra_rows)
    out_df = pd.concat([df.reset_index(drop=True), extra_df], axis=1)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dst_csv, index=False)
    print(f"      Saved {dst_csv.name} ({len(out_df):,} rows x {len(out_df.columns)} cols)")
    return out_df


def _prep_xy(df: pd.DataFrame, feature_cols: List[str], num_cols: List[str], cat_cols: List[str]):
    X = df[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].fillna("none").astype(str)
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    y = df["label"].astype(int).copy()
    return X, y


def _build_candidates() -> Dict[str, Tuple[Pipeline, List[str], List[str], List[str]]]:
    """Return candidate (pipeline, all_features, numeric_features, categorical_features)."""
    def make_hgb(num_cols, max_iter, lr, depth, l2=0.0):
        cat_idx = list(range(len(num_cols), len(num_cols) + len(CATEGORICAL_FEATURE_COLUMNS)))
        return Pipeline(
            steps=[
                (
                    "preprocessor",
                    ColumnTransformer(
                        transformers=[
                            ("num", "passthrough", num_cols),
                            (
                                "cat",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1,
                                    min_frequency=100,
                                ),
                                CATEGORICAL_FEATURE_COLUMNS,
                            ),
                        ]
                    ),
                ),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=max_iter,
                        learning_rate=lr,
                        max_depth=depth,
                        l2_regularization=l2,
                        categorical_features=cat_idx,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    lr_42 = Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), EXTENDED_NUMERIC_FEATURE_COLUMNS),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True),
                            CATEGORICAL_FEATURE_COLUMNS,
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1200, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )

    rf_42 = Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        ("num", "passthrough", EXTENDED_NUMERIC_FEATURE_COLUMNS),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", min_frequency=250, sparse_output=False),
                            CATEGORICAL_FEATURE_COLUMNS,
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=22,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return {
        "Day 4 Baseline (HistGB, 32f)": (
            make_hgb(NUMERIC_FEATURE_COLUMNS, max_iter=150, lr=0.08, depth=8, l2=0.0),
            DAY4_FEATURES,
            NUMERIC_FEATURE_COLUMNS,
            CATEGORICAL_FEATURE_COLUMNS,
        ),
        "Logistic Regression (42f)": (
            lr_42,
            DAY5_FEATURES,
            EXTENDED_NUMERIC_FEATURE_COLUMNS,
            CATEGORICAL_FEATURE_COLUMNS,
        ),
        "Tuned Random Forest (42f)": (
            rf_42,
            DAY5_FEATURES,
            EXTENDED_NUMERIC_FEATURE_COLUMNS,
            CATEGORICAL_FEATURE_COLUMNS,
        ),
        "Tuned HistGB A (42f, d10)": (
            make_hgb(EXTENDED_NUMERIC_FEATURE_COLUMNS, max_iter=220, lr=0.06, depth=10, l2=0.5),
            DAY5_FEATURES,
            EXTENDED_NUMERIC_FEATURE_COLUMNS,
            CATEGORICAL_FEATURE_COLUMNS,
        ),
        "Tuned HistGB B (42f, d12)": (
            make_hgb(EXTENDED_NUMERIC_FEATURE_COLUMNS, max_iter=260, lr=0.05, depth=12, l2=1.0),
            DAY5_FEATURES,
            EXTENDED_NUMERIC_FEATURE_COLUMNS,
            CATEGORICAL_FEATURE_COLUMNS,
        ),
    }


def _evaluate(name: str, pipe: Pipeline, X_eval: pd.DataFrame, y_eval: pd.Series, train_secs: float):
    t0 = time.perf_counter()
    y_pred = pipe.predict(X_eval)
    infer_ms_1k = (time.perf_counter() - t0) / max(len(X_eval), 1) * 1_000_000.0
    y_prob = pipe.predict_proba(X_eval)[:, 1]
    cm = confusion_matrix(y_eval, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    metrics = {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_eval, y_pred)), 5),
        "precision": round(float(precision_score(y_eval, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_eval, y_pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_eval, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_eval, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_eval, y_prob)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": round(float(fpr), 5),
        "false_negative_rate": round(float(fnr), 5),
        "train_time_seconds": round(float(train_secs), 3),
        "inference_ms_per_1k": round(float(infer_ms_1k), 3),
        "composite_score": round(
            0.40 * float(f1_score(y_eval, y_pred, zero_division=0))
            + 0.30 * float(recall_score(y_eval, y_pred, zero_division=0))
            + 0.20 * float(precision_score(y_eval, y_pred, zero_division=0))
            + 0.10 * (1.0 - float(fpr)),
            5,
        ),
    }
    return metrics, cm


def _compute_permutation_importance(pipe: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, feature_cols: List[str]):
    sample_n = min(len(X_val), 6000)
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X_val), size=sample_n, replace=False)
    X_s = X_val.iloc[idx]
    y_s = y_val.iloc[idx]
    perm = permutation_importance(
        pipe, X_s, y_s, n_repeats=3, scoring="f1", random_state=RANDOM_STATE, n_jobs=-1
    )
    items = [
        {"feature": col, "importance": round(float(m), 5), "std": round(float(s), 5)}
        for col, m, s in zip(feature_cols, perm.importances_mean, perm.importances_std)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:15]


def _generate_plots(
    val_results: Dict[str, Dict[str, object]],
    test_cm: np.ndarray,
    selected_name: str,
    importances: List[Dict[str, object]],
    reports_dir: Path,
) -> None:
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

    # 1. Final Test Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    sns.heatmap(
        test_cm,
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
        f"Day 5 Confusion Matrix — {selected_name}\n(Locked Held-Out Test Set: 46,836 URLs)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(reports_dir / "day5_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Validation Model Comparison Chart
    names = list(val_results.keys())
    metric_keys = ["precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = ["#64748b", "#38bdf8", "#22d3ee", "#10b981", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(len(metric_labels))
    bar_w = 0.15
    offset_start = -(len(names) - 1) * bar_w / 2
    for i, name in enumerate(names):
        vals = [float(val_results[name][k]) for k in metric_keys]
        bars = ax.bar(x + offset_start + i * bar_w, vals, width=bar_w, label=name, color=colors[i % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0007, f"{h:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.985, 1.003)
    ax.set_ylabel("Validation Score (Zoomed)")
    ax.set_title("Day 5 Validation Model Comparison (No Test-Set Peeking)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", fontsize=8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(reports_dir / "day5_model_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Feature Importance (Permutation Importance on Validation sample)
    top_imp = [i for i in importances if i["importance"] > 0][:12]
    if not top_imp:
        top_imp = importances[:12]
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    labels = [i["feature"] for i in reversed(top_imp)]
    vals = [i["importance"] for i in reversed(top_imp)]
    ax.barh(labels, vals, color="#22d3ee")
    ax.set_xlabel("Mean F1 Drop When Feature Shuffled (Permutation Importance)")
    ax.set_title(f"Top Feature Importances — {selected_name}", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(reports_dir / "day5_feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    print("[1/6] Loading Day 3 CSVs and extracting 10 new offline Day 5 features...")
    train_full_df = _extract_day5_df(DAY3_TRAIN_CSV, DAY5_TRAIN_CSV)
    test_full_df = _extract_day5_df(DAY3_TEST_CSV, DAY5_TEST_CSV)

    # Defensive zero-overlap check
    tr_keys = set(train_full_df["url"].astype(str).apply(_canonical_dedupe_key))
    te_keys = set(test_full_df["url"].astype(str).apply(_canonical_dedupe_key))
    overlap = len(tr_keys.intersection(te_keys))
    if overlap > 0:
        raise RuntimeError(f"Duplicate URL leakage detected: {overlap}")

    print("[2/6] Creating strict Train (85%) / Validation (15%) split from training data...")
    tr_df, val_df = train_test_split(
        train_full_df,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=train_full_df["label"].astype(int),
    )
    print(
        f"      Fit Train: {len(tr_df):,} | Val (tuning/selection): {len(val_df):,} | "
        f"Locked Test: {len(test_full_df):,} | Overlap: {overlap}"
    )

    print("[3/6] Evaluating 5 candidates strictly on Validation set (Test stays locked)...")
    candidates = _build_candidates()
    val_results: Dict[str, Dict[str, object]] = {}
    best_name = ""
    best_score = -1.0

    for name, (pipe, feat_cols, num_cols, cat_cols) in candidates.items():
        X_tr, y_tr = _prep_xy(tr_df, feat_cols, num_cols, cat_cols)
        X_val, y_val = _prep_xy(val_df, feat_cols, num_cols, cat_cols)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        secs = time.perf_counter() - t0
        metrics, _ = _evaluate(name, pipe, X_val, y_val, secs)
        val_results[name] = metrics
        print(
            f"      {name:30s} | F1={metrics['f1_score']:.5f} | Rec={metrics['recall']:.5f} | "
            f"Prec={metrics['precision']:.5f} | FPR={metrics['false_positive_rate']:.5f} | "
            f"FP={metrics['confusion_matrix']['fp']:2d} | FN={metrics['confusion_matrix']['fn']:3d}"
        )
        if metrics["composite_score"] > best_score:
            best_score = metrics["composite_score"]
            best_name = name

    print(f"      -> Validation Winner: {best_name} (composite={best_score:.5f})")

    print("[4/6] Computing permutation feature importance on Validation sample...")
    win_pipe_val, win_feats, win_nums, win_cats = candidates[best_name]
    X_val_w, y_val_w = _prep_xy(val_df, win_feats, win_nums, win_cats)
    importances = _compute_permutation_importance(win_pipe_val, X_val_w, y_val_w, win_feats)
    print("      Top 5 features:", [(i["feature"], i["importance"]) for i in importances[:5]])

    print("[5/6] Refitting winning model on FULL Train set and evaluating ONCE on locked Test set...")
    # Build fresh pipeline of the winning config to refit cleanly on all 187,344 train rows
    final_candidates = _build_candidates()
    final_pipe, final_feats, final_nums, final_cats = final_candidates[best_name]
    X_train_full, y_train_full = _prep_xy(train_full_df, final_feats, final_nums, final_cats)
    X_test_full, y_test_full = _prep_xy(test_full_df, final_feats, final_nums, final_cats)

    t0 = time.perf_counter()
    final_pipe.fit(X_train_full, y_train_full)
    final_train_secs = time.perf_counter() - t0
    test_metrics, test_cm = _evaluate(best_name, final_pipe, X_test_full, y_test_full, final_train_secs)

    # Load real Day 4 test metrics for honest side-by-side comparison
    day4_meta_path = MODELS_DIR / "model_metadata.json"
    day4_backup_meta = MODELS_DIR / "day4_model_metadata.json"
    day4_backup_pkl = MODELS_DIR / "day4_baseline_model.pkl"
    if not day4_backup_meta.exists() and day4_meta_path.exists():
        shutil.copy2(day4_meta_path, day4_backup_meta)
    if not day4_backup_pkl.exists() and (MODELS_DIR / "phishing_url_model.pkl").exists():
        shutil.copy2(MODELS_DIR / "phishing_url_model.pkl", day4_backup_pkl)

    with open(day4_backup_meta, "r", encoding="utf-8") as fh:
        day4_meta = json.load(fh)
    day4_test = day4_meta["evaluation_metrics"]

    print(
        f"      DAY 4 TEST: Acc={day4_test['accuracy']:.5f} | Prec={day4_test['precision']:.5f} | "
        f"Rec={day4_test['recall']:.5f} | F1={day4_test['f1_score']:.5f} | "
        f"FP={day4_test['confusion_matrix']['fp']} | FN={day4_test['confusion_matrix']['fn']}"
    )
    print(
        f"      DAY 5 TEST: Acc={test_metrics['accuracy']:.5f} | Prec={test_metrics['precision']:.5f} | "
        f"Rec={test_metrics['recall']:.5f} | F1={test_metrics['f1_score']:.5f} | "
        f"FP={test_metrics['confusion_matrix']['fp']} | FN={test_metrics['confusion_matrix']['fn']}"
    )

    # Synthetic OOD sanity check (never claimed as real benchmark accuracy!)
    ood_urls = [
        ("https://www.example.org", "Root benign"),
        ("https://www.example.org/research/paper", "Deep-path benign"),
        ("https://karunya.edu.in/research", "Institutional deep-path benign"),
        ("https://www.st-margaretmarys.manchester.sch.uk", "Multi-part .sch.uk benign"),
        ("https://bit.ly/3example", "URL shortener"),
        ("http://paypal.secure-verify.example.xyz/login/update", "Brand impersonation phishing"),
        ("http://192.0.2.45:8080/portal/login", "IP + port phishing"),
    ]
    ood_rows = []
    for u, desc in ood_urls:
        ft = extract_url_features(u)
        b, s, d, st = ft["basic_features"], ft["security_features"], ft["domain_features"], ft["structure_features"]
        br = d["brand_impersonation"]
        rmap = {
            "is_parseable": int(ft["is_parseable"]),
            "url_length": b["url_length"],
            "domain_length": b["domain_length"],
            "subdomain_count": b["subdomain_count"],
            "dot_count": b["dot_count"],
            "hyphen_count": b["hyphen_count"],
            "total_hyphen_count": b["total_hyphen_count"],
            "digit_count": b["digit_count"],
            "domain_digit_ratio": st["domain_digit_ratio"],
            "domain_digit_count": b["domain_digit_count"],
            "special_char_count": b["special_char_count"],
            "path_segment_count": b["path_segment_count"],
            "query_param_count": b["query_param_count"],
            "has_fragment": int(b["has_fragment"]),
            "uses_https": int(s["uses_https"]),
            "assumed_scheme": int(s["assumed_scheme"]),
            "is_ip_address": int(s["is_ip_address"]),
            "has_at_symbol": int(s["has_at_symbol"]),
            "at_in_authority": int(s["at_in_authority"]),
            "has_suspicious_encoding": int(s["has_suspicious_encoding"]),
            "percent_encoded_count": s["percent_encoded_count"],
            "is_punycode": int(s["is_punycode"]),
            "has_suspicious_domain_pattern": int(s["has_suspicious_domain_pattern"]),
            "domain_entropy": s["domain_entropy"],
            "uses_non_standard_port": int(s["uses_non_standard_port"]),
            "is_shortener": int(s["is_shortener"]),
            "keyword_count": s["keyword_count"],
            "has_double_slash_in_path": int(s["has_double_slash_in_path"]),
            "has_whitespace_or_control": int(s["has_whitespace_or_control"]),
            "is_private_or_local": int(d["is_private_or_local"]),
            "brand_impersonation_detected": int(br["detected"]),
            "path_length": st["path_length"],
            "query_length": st["query_length"],
            "url_entropy": st["url_entropy"],
            "url_special_char_ratio": st["url_special_char_ratio"],
            "has_suspicious_path_or_query": int(st["has_suspicious_path_or_query"]),
            "has_suspicious_tld": int(st["has_suspicious_tld"]),
            "is_institutional_tld": int(st["is_institutional_tld"]),
            "max_consonant_run": st["max_consonant_run"],
            "has_www_prefix": int(st["has_www_prefix"]),
            "scheme": str(s["scheme"] or "unknown"),
            "public_suffix": str(d["public_suffix"] or "none"),
        }
        x1 = pd.DataFrame([{c: rmap[c] for c in final_feats}], columns=final_feats)
        prob = float(final_pipe.predict_proba(x1)[0][1])
        pred_lbl = "Phishing" if prob >= 0.5 else "Benign"
        ood_rows.append((u, desc, pred_lbl, round(prob, 4)))

    print("[6/6] Saving improved model artifact, metadata, plots, and Day 5 evaluation report...")
    model_path = MODELS_DIR / "phishing_url_model.pkl"
    joblib.dump(final_pipe, model_path, compress=3)
    model_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model_name": best_name,
        "selection_reason": (
            f"Selected '{best_name}' strictly on the 15% Validation split "
            f"(composite={best_score:.5f}, F1={val_results[best_name]['f1_score']:.5f}, "
            f"Recall={val_results[best_name]['recall']:.5f}) without peeking at the locked Test set."
        ),
        "dataset_used": "PhiUSIIL Phishing URL Dataset (UCI ID 967)",
        "label_mapping": {"0": "Benign", "1": "Phishing"},
        "feature_names": final_feats,
        "numeric_features": final_nums,
        "categorical_features": final_cats,
        "new_day5_features": DAY5_NUMERIC_FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "split_info": {
            "fit_train_rows": int(len(tr_df)),
            "validation_rows": int(len(val_df)),
            "full_train_rows": int(len(train_full_df)),
            "test_rows": int(len(test_full_df)),
            "duplicate_overlap_count": overlap,
            "feature_count": len(final_feats),
        },
        "validation_results": val_results,
        "evaluation_metrics": test_metrics,
        "day4_baseline_test_metrics": day4_test,
        "top_permutation_features": importances,
        "is_final_qcrcl_model": False,
        "model_file_size_mb": model_mb,
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    _generate_plots(val_results, test_cm, best_name, importances, REPORTS_DIR)

    # Write detailed Day 5 evaluation report
    val_table = [
        "| Model | Val Acc | Val Prec | Val Rec | Val F1 | Val AUC | FPR | FNR | FP | FN | Composite |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in val_results.items():
        mark = " *(selected)*" if name == best_name else ""
        cm_d = m["confusion_matrix"]
        val_table.append(
            f"| {name}{mark} | {m['accuracy']:.5f} | {m['precision']:.5f} | {m['recall']:.5f} | "
            f"{m['f1_score']:.5f} | {m['roc_auc']:.5f} | {m['false_positive_rate']:.5f} | "
            f"{m['false_negative_rate']:.5f} | {cm_d['fp']} | {cm_d['fn']} | {m['composite_score']:.5f} |"
        )

    d4_cm = day4_test["confusion_matrix"]
    d5_cm = test_metrics["confusion_matrix"]
    fp_diff = d5_cm["fp"] - d4_cm["fp"]
    fn_diff = d5_cm["fn"] - d4_cm["fn"]

    imp_lines = "\n".join(
        f"| `{i['feature']}` | `{i['importance']:.5f}` | `{i['std']:.5f}` |"
        for i in importances
    )
    ood_lines = "\n".join(
        f"| `{u}` | {d} | **{p}** | `{pr:.4f}` |"
        for u, d, p, pr in ood_rows
    )

    report_md = f"""# QCRCL — Day 5 Model Improvement & Evaluation Report

> **Model Version:** `{MODEL_VERSION}`
> **Selected Model:** **`{best_name}`** (`models/phishing_url_model.pkl`, `{model_mb} MB`)
> **Generated:** {metadata['saved_at']}
> **Status:** Improved baseline classifier — **NOT the final QCRCL novelty**.

---

## 1. Error Analysis Summary (from Day 4)

See [reports/day5_error_analysis.md](day5_error_analysis.md) for full samples.
- **Day 4 Test Errors:** `154` total (`45` FP, `109` FN) out of `46,836` URLs.
- **FP Pattern:** `100.0%` HTTPS, `0.0%` path segments, `31.1%` had `>1` subdomain, heavily concentrated on legitimate school/city/government multi-part TLDs (`.sch.uk`, `.edu.au`, `.ao.it`, `.hyogo.jp`).
- **FN Pattern:** `100.0%` HTTPS, `100.0%` bare-root (`0` path segments), `45.9%` `.com`, `97.2%` zero sensitive keywords.

---

## 2. Feature Extraction Improvements (32 → 42 features)

Added 10 offline, non-duplicate features to [modules/url_feature_extractor.py](file:///c:/Users/caldw/OneDrive/Desktop/Mini%20Project/qr_risk_detection/modules/url_feature_extractor.py):
- `path_length`, `query_length`, `url_entropy`
- `domain_digit_ratio`, `url_special_char_ratio`
- `has_suspicious_path_or_query`, `has_suspicious_tld`, `is_institutional_tld`
- `max_consonant_run`, `has_www_prefix`

All 32 existing Day 2–4 features remain unchanged for full backwards compatibility.

---

## 3. Train / Validation / Locked-Test Methodology

- **Fit Train (`85%` of Day 3 Train):** `{len(tr_df):,}` rows
- **Validation (`15%` of Day 3 Train):** `{len(val_df):,}` rows — **used exclusively for candidate comparison & selection**
- **Locked Test Set (Day 3 Test):** `{len(test_full_df):,}` rows — **evaluated ONCE after selection**
- **Canonical URL Overlap (Train vs Test):** `{overlap}`

### Validation Set Comparison (All 5 Candidates)

{chr(10).join(val_table)}

---

## 4. Final Locked Held-Out Test Comparison (Day 4 vs Day 5)

| Metric | Day 4 Baseline (`HistGB`, 32f) | Day 5 Selected (`{best_name}`) | Change |
| :--- | ---: | ---: | ---: |
| Accuracy | `{day4_test['accuracy']:.5f}` | `{test_metrics['accuracy']:.5f}` | `{test_metrics['accuracy'] - day4_test['accuracy']:+.5f}` |
| Precision | `{day4_test['precision']:.5f}` | `{test_metrics['precision']:.5f}` | `{test_metrics['precision'] - day4_test['precision']:+.5f}` |
| Recall (Phishing) | `{day4_test['recall']:.5f}` | `{test_metrics['recall']:.5f}` | `{test_metrics['recall'] - day4_test['recall']:+.5f}` |
| F1-Score | `{day4_test['f1_score']:.5f}` | `{test_metrics['f1_score']:.5f}` | `{test_metrics['f1_score'] - day4_test['f1_score']:+.5f}` |
| ROC-AUC | `{day4_test['roc_auc']:.5f}` | `{test_metrics['roc_auc']:.5f}` | `{test_metrics['roc_auc'] - day4_test['roc_auc']:+.5f}` |
| False Positives (`FP`) | `{d4_cm['fp']}` | `{d5_cm['fp']}` | `{fp_diff:+d}` |
| False Negatives (`FN`) | `{d4_cm['fn']}` | `{d5_cm['fn']}` | `{fn_diff:+d}` |
| False Positive Rate | `{day4_test['false_positive_rate']:.5f}` | `{test_metrics['false_positive_rate']:.5f}` | `{test_metrics['false_positive_rate'] - day4_test['false_positive_rate']:+.5f}` |
| False Negative Rate | `{day4_test['false_negative_rate']:.5f}` | `{test_metrics['false_negative_rate']:.5f}` | `{test_metrics['false_negative_rate'] - day4_test['false_negative_rate']:+.5f}` |
| True Negatives / True Positives | `{d4_cm['tn']:,}` / `{d4_cm['tp']:,}` | `{d5_cm['tn']:,}` / `{d5_cm['tp']:,}` | — |

---

## 5. Top 15 Feature Importances (Permutation Importance on Validation Sample)

| Feature | Mean F1 Drop | Std |
| :--- | ---: | ---: |
{imp_lines}

---

## 6. Realistic Out-of-Distribution (OOD) Sanity Check

| URL | Description | Prediction | `p(phishing)` |
| :--- | :--- | :--- | ---: |
{ood_lines}

*Note:* Even with improved lexical features, **PhiUSIIL's single-dataset root-homepage bias persists** on normal deep-linked websites (`/research/paper`, `/research`). Adding a second diverse dataset containing legitimate deep-path URLs remains the top recommended data improvement.

---

## 7. Visualizations

- `reports/day5_confusion_matrix.png`
- `reports/day5_model_comparison.png`
- `reports/day5_feature_importance.png`

---

## 8. Limitations

- **Single-dataset bias remains:** PhiUSIIL benign URLs are overwhelmingly root homepages (`path_segment_count == 0`).
- **Offline lexical features only:** No live destination HTML, TLS/WHOIS, redirect chain resolution, or OCR surrounding-context extraction.
- **Not a guarantee of safety:** ML probabilities are baseline estimates, not guaranteed real-world phishing probabilities.
- **QCRCL novelty deferred:** Context-Route Consistency Learning and mismatch-based training are not implemented yet.
"""
    (REPORTS_DIR / "day5_evaluation.md").write_text(report_md, encoding="utf-8")
    print(f"Day 5 pipeline finished in {time.time() - t_start:.1f}s. Model size: {model_mb} MB")


if __name__ == "__main__":
    main()
