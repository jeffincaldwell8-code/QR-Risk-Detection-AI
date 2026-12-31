"""Day 9 — Train & Save QCRCL Context-Route Consistency Model.

Trains 3 separate ML models strictly on the grouped Train/Val split of the
controlled SYNTHETIC QCRCL dataset (NEVER touches models/phishing_url_model.pkl!).

Usage:
    py scripts/train_qcrcl_model.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.qcrcl_feature_extractor import (
    QCRCL_ALL_FEATURES,
    QCRCL_CATEGORICAL_FEATURES,
    QCRCL_NUMERIC_FEATURES,
    extract_qcrcl_features,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_VERSION = "0.1.0-day9-experimental-synthetic"
RANDOM_STATE = 42


def _build_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    rows: List[Dict[str, object]] = []
    for row in df.to_dict(orient="records"):
        feat = extract_qcrcl_features(
            context_text=row.get("context_text", ""),
            context_purpose=row.get("context_purpose", "Unknown purpose"),
            destination_title=row.get("destination_title", ""),
            destination_text=row.get("destination_text", ""),
            destination_purpose=row.get("destination_purpose", "Unknown purpose"),
            website_behavior_indicators=row.get("website_behavior_indicators", ""),
            redirect_indicators=row.get("redirect_indicators", ""),
            website_content_available=row.get("website_content_available", 1),
            url_risk_indicator_count=row.get("url_risk_indicators", 0),
            domain_risk_indicator_count=row.get("domain_risk_indicators", 0),
        )
        rows.append({col: feat[col] for col in QCRCL_ALL_FEATURES})

    X = pd.DataFrame(rows, columns=QCRCL_ALL_FEATURES)
    y = df["context_destination_match"].astype(int).reset_index(drop=True)
    return X, y


def _build_models() -> Dict[str, Pipeline]:
    def make_pre():
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), QCRCL_NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    QCRCL_CATEGORICAL_FEATURES,
                ),
            ]
        )

    return {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", make_pre()),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("preprocessor", make_pre()),
                ("classifier", DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", make_pre()),
                ("classifier", RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
    }


def _eval_metrics(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, object]:
    y_pred = pipe.predict(X)
    y_prob = pipe.predict_proba(X)[:, 1] if hasattr(pipe, "predict_proba") else None
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4) if (y_prob is not None and y.nunique() > 1) else None,
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DIR / "qcrcl_train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "qcrcl_val.csv")

    print(f"[1/4] Preparing label-free QCRCL features (Train={len(train_df)}, Val={len(val_df)})...")
    X_train, y_train = _build_xy(train_df)
    X_val, y_val = _build_xy(val_df)
    groups_train = train_df["group_family"].astype(str)

    # Confirm zero label leakage in feature names!
    for forbidden in ("context_destination_match", "mismatch_type", "phishing_label"):
        assert forbidden not in QCRCL_ALL_FEATURES, f"Leakage detected: {forbidden}"

    print("[2/4] Comparing Logistic Regression, Decision Tree, and Random Forest (5-fold GroupKFold + Val)...")
    candidates = _build_models()
    gkf = GroupKFold(n_splits=5)
    val_results: Dict[str, Dict[str, object]] = {}
    cv_results: Dict[str, Dict[str, float]] = {}

    best_name = ""
    best_key = (-1.0, -1.0)
    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=gkf, groups=groups_train, scoring="f1")
        pipe.fit(X_train, y_train)
        vm = _eval_metrics(pipe, X_val, y_val)
        val_results[name] = vm
        cv_results[name] = {
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
        }
        print(
            f"      {name:20s} | CV F1={np.mean(cv_scores):.4f}±{np.std(cv_scores):.4f} | "
            f"Val F1={vm['f1_score']:.4f} | Val Acc={vm['accuracy']:.4f} | AUC={vm['roc_auc']}"
        )
        # Prefer higher Val F1, break ties with simpler model order (CV F1 mean).
        key = (float(vm["f1_score"]), float(np.mean(cv_scores)))
        if key > best_key:
            best_key = key
            best_name = name

    print(f"[3/4] Selected '{best_name}' — refitting on Train + Val ({len(train_df) + len(val_df)} rows)...")
    full_train_df = pd.concat([train_df, val_df], ignore_index=True)
    X_full, y_full = _build_xy(full_train_df)
    final_pipe = _build_models()[best_name]
    final_pipe.fit(X_full, y_full)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "qcrcl_consistency_model.pkl"
    meta_path = MODELS_DIR / "qcrcl_model_metadata.json"
    joblib.dump(final_pipe, model_path, compress=3)

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model_name": best_name,
        "trained_on_synthetic": True,
        "real_world_validated": False,
        "dataset_used": "data/qcrcl_context_route_dataset.csv (qcrcl_controlled_synthetic_v1)",
        "label_mapping": {
            "1": "Consistent (Context-Route Match)",
            "0": "Inconsistent (Context-Route Mismatch)",
        },
        "feature_names": QCRCL_ALL_FEATURES,
        "numeric_features": QCRCL_NUMERIC_FEATURES,
        "categorical_features": QCRCL_CATEGORICAL_FEATURES,
        "cv_results": cv_results,
        "validation_results": val_results,
        "train_plus_val_rows": int(len(full_train_df)),
        "model_file_size_kb": round(model_path.stat().st_size / 1024, 1),
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "disclaimer": (
            "Experimental consistency model trained strictly on controlled synthetic data. "
            "Do NOT interpret its scores as real-world phishing detection accuracy."
        ),
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"[4/4] Saved {model_path} ({metadata['model_file_size_kb']} KB) & {meta_path}")


if __name__ == "__main__":
    main()
