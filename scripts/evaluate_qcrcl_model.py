"""Day 9 — Evaluate QCRCL Consistency Model & Compare Against Baselines.

Compares honestly on the locked synthetic test split (data/processed/qcrcl_test.csv):
    A. Existing Day 5 URL-only phishing model (evaluated on the same test pairs'
       destination URLs — shows clearly that URL features alone cannot distinguish
       clean-URL context-route mismatches!)
    B. Existing Day 8 rule-based context-route consistency analyzer
    C. New Day 9 QCRCL ML consistency model
    D. Combined system view (kept strictly separate — phishing + consistency flags!)

Outputs:
    reports/day9_qcrcl_confusion_matrix.png
    reports/day9_qcrcl_model_comparison.png
    reports/day9_qcrcl_evaluation.md
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.context_route_consistency import analyze_context_route_consistency
from modules.ml_predictor import get_predictor
from modules.qcrcl_feature_extractor import QCRCL_ALL_FEATURES, extract_qcrcl_features

TEST_CSV = PROJECT_ROOT / "data" / "processed" / "qcrcl_test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "qcrcl_consistency_model.pkl"
META_PATH = PROJECT_ROOT / "models" / "qcrcl_model_metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _metrics_dict(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    # Note: here label 1 = Consistent, 0 = Mismatch; we report BOTH standard
    # binary metrics and Mismatch-detection recall explicitly for clarity!
    mismatch_recall = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mismatch_recall": round(float(mismatch_recall), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None,
        "cm": cm,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main() -> None:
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

    test_df = pd.read_csv(TEST_CSV)
    with open(META_PATH, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    qcrcl_pipe = joblib.load(MODEL_PATH)
    y_true = test_df["context_destination_match"].astype(int).to_numpy()

    # Build QCRCL feature matrix
    feat_rows = []
    for row in test_df.to_dict(orient="records"):
        fd = extract_qcrcl_features(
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
        feat_rows.append({c: fd[c] for c in QCRCL_ALL_FEATURES})
    X_test = pd.DataFrame(feat_rows, columns=QCRCL_ALL_FEATURES)

    # C. Day 9 QCRCL ML consistency model
    ml_pred = qcrcl_pipe.predict(X_test)
    ml_prob = qcrcl_pipe.predict_proba(X_test)[:, 1]
    m_ml = _metrics_dict(y_true, ml_pred, ml_prob)

    # B. Day 8 Rule-based context-route consistency analyzer
    rule_preds = []
    rule_scores = []
    for row in test_df.to_dict(orient="records"):
        ctx_d = {"context_available": bool(str(row.get("context_text", "")).strip()), "context_source": "manual_input"}
        ctx_p = {"detected_purpose": str(row.get("context_purpose", "Unknown purpose")), "relevant_keywords": str(row.get("context_text", "")).lower().split()}
        beh = [b for b in str(row.get("website_behavior_indicators", "")).split(";") if b and b != "nan"]
        if "https_downgrade" in str(row.get("redirect_indicators", "")):
            beh.append("https_downgrade")
        dst_p = {
            "detected_purpose": str(row.get("destination_purpose", "Unknown purpose")),
            "relevant_keywords": str(row.get("destination_title", "")).lower().split(),
            "behavior_indicators": beh,
            "website_available": bool(row.get("website_content_available", 1)),
            "evidence_sources": ["website_title", "website_text"],
        }
        cs = analyze_context_route_consistency(ctx_d, ctx_p, dst_p)
        sc = cs["consistency_score"] if cs["consistency_score"] is not None else 50
        rule_scores.append(sc / 100.0)
        rule_preds.append(1 if sc >= 55 else 0)
    m_rule = _metrics_dict(y_true, np.array(rule_preds), np.array(rule_scores))

    # A. Day 5 URL-only phishing model (checks how often it flags a mismatch purely from URL)
    url_predictor = get_predictor()
    url_only_preds = []
    url_only_probs = []
    for url in test_df["destination_url"].astype(str):
        r = url_predictor.predict_url(url)
        # Map Benign(0)->1 (allow/consistent proxy) and Phishing(1)->0 (flag proxy) ONLY to illustrate URL-only limitation!
        if r.get("available"):
            url_only_preds.append(1 if r["predicted_class"] == 0 else 0)
            url_only_probs.append(float(r["benign_probability"]))
        else:
            url_only_preds.append(1)
            url_only_probs.append(0.5)
    m_url = _metrics_dict(y_true, np.array(url_only_preds), np.array(url_only_probs))

    # D. Combined complementary view (flags if EITHER Day 5 ML flags phishing OR Day 9 QCRCL flags mismatch)
    comb_preds = np.where((np.array(url_only_preds) == 0) | (ml_pred == 0), 0, 1)
    m_comb = _metrics_dict(y_true, comb_preds)

    # Save plots
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        m_ml["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Mismatch (0)", "Pred Match (1)"],
        yticklabels=["Actual Mismatch (0)", "Actual Match (1)"],
        cbar=False,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Day 9 QCRCL Confusion Matrix — {meta['selected_model_name']}\n"
        f"(Synthetic Locked Test Set: {len(test_df)} pairs)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "day9_qcrcl_confusion_matrix.png", dpi=150)
    plt.close(fig)

    labels_m = ["Accuracy", "F1 (Match)", "Mismatch Recall", "ROC-AUC"]
    names = ["A. Day 5 URL-Only", "B. Day 8 Rule QCRCL", "C. Day 9 ML QCRCL", "D. Combined Alert"]
    series = [
        [m_url["accuracy"], m_url["f1_score"], m_url["mismatch_recall"], m_url["roc_auc"] or 0],
        [m_rule["accuracy"], m_rule["f1_score"], m_rule["mismatch_recall"], m_rule["roc_auc"] or 0],
        [m_ml["accuracy"], m_ml["f1_score"], m_ml["mismatch_recall"], m_ml["roc_auc"] or 0],
        [m_comb["accuracy"], m_comb["f1_score"], m_comb["mismatch_recall"], 0],
    ]
    colors = ["#64748b", "#38bdf8", "#22d3ee", "#10b981"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(labels_m))
    bw = 0.19
    for idx, (n, vals) in enumerate(zip(names, series)):
        bars = ax.bar(x + (idx - 1.5) * bw, vals, width=bw, label=n, color=colors[idx])
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_m)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (Synthetic Test Set)")
    ax.set_title("QCRCL Experimental Comparison — Synthetic Paired Test Set\n(NOT real-world phishing performance)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "day9_qcrcl_model_comparison.png", dpi=150)
    plt.close(fig)

    # Save Markdown evaluation report
    eval_md = f"""# Day 9 — QCRCL Experimental Model Evaluation & Baseline Comparison

> **Model:** `{meta['selected_model_name']}` (`{meta['model_version']}`)
> **Test Set:** `data/processed/qcrcl_test.csv` (`{len(test_df)}` grouped synthetic context-route pairs; `0` group-family overlap with Train/Val)
> **CRITICAL HONESTY WARNING:** This dataset is **100% controlled synthetic** (RFC 2606 domains). These numbers measure pipeline consistency-learning capability ONLY and **must NOT be reported as real-world phishing detection accuracy**.

---

## 1. Comparative Results (Same Synthetic Locked Test Set: `{len(test_df)}` Pairs)

| System | Accuracy | Precision (Match) | Recall (Match) | F1 (Match) | Mismatch Recall (`0`) | FPR | FNR | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Day 5 URL-Only Phishing Model *(proxy)* | `{m_url['accuracy']:.4f}` | `{m_url['precision']:.4f}` | `{m_url['recall']:.4f}` | `{m_url['f1_score']:.4f}` | `{m_url['mismatch_recall']:.4f}` | `{m_url['fpr']:.4f}` | `{m_url['fnr']:.4f}` | `{m_url['roc_auc']}` |
| B. Day 8 Rule-Based QCRCL Consistency | `{m_rule['accuracy']:.4f}` | `{m_rule['precision']:.4f}` | `{m_rule['recall']:.4f}` | `{m_rule['f1_score']:.4f}` | `{m_rule['mismatch_recall']:.4f}` | `{m_rule['fpr']:.4f}` | `{m_rule['fnr']:.4f}` | `{m_rule['roc_auc']}` |
| **C. Day 9 QCRCL ML Consistency (`{meta['selected_model_name']}`)** | **`{m_ml['accuracy']:.4f}`** | **`{m_ml['precision']:.4f}`** | **`{m_ml['recall']:.4f}`** | **`{m_ml['f1_score']:.4f}`** | **`{m_ml['mismatch_recall']:.4f}`** | **`{m_ml['fpr']:.4f}`** | **`{m_ml['fnr']:.4f}`** | **`{m_ml['roc_auc']}`** |
| D. Combined (Alert if Phishing OR Mismatch) | `{m_comb['accuracy']:.4f}` | `{m_comb['precision']:.4f}` | `{m_comb['recall']:.4f}` | `{m_comb['f1_score']:.4f}` | `{m_comb['mismatch_recall']:.4f}` | `{m_comb['fpr']:.4f}` | `{m_comb['fnr']:.4f}` | N/A |

*Note on System A:* The Day 5 URL-only model was trained on PhiUSIIL (which flags URLs with paths as phishing). Evaluating it against synthetic context-route pairs is **only** an illustration showing that URL features have zero access to the advertised QR context (`context_text`). Phishing classification and context-route mismatch classification remain **separate tasks**.

---

## 2. QCRCL ML Confusion Matrix (`{meta['selected_model_name']}`)

| | Predicted Mismatch (`0`) | Predicted Match (`1`) |
| :--- | ---: | ---: |
| **Actual Mismatch (`0`)** | TN = `{m_ml['tn']}` | FP = `{m_ml['fp']}` |
| **Actual Match (`1`)** | FN = `{m_ml['fn']}` | TP = `{m_ml['tp']}` |

---

## 3. Interpretation & Does QCRCL Add Value?

- **Complementary Signal:** Unlike the URL-only model (which never reads the QR poster context or compares it against HTML purpose/behavior), QCRCL specifically distinguishes *compatible* pairs (e.g., *Education ↔ Campus Login*) from *unexpected mismatches* (e.g., *Event registration ↔ Banking credentials*).
- **Combined Alert Caution:** Simply OR-ing the Day 5 URL model with QCRCL increases false alarms on benign deep-path URLs because of PhiUSIIL's root-homepage bias. A future validated study should fuse calibrated models on **real** paired data.
- **No Claim of Scientific Proof:** High accuracy on controlled synthetic pairs does **not** prove generalization to real-world adversarial QR phishing posters.

---

## 4. Visualizations

- `reports/day9_qcrcl_confusion_matrix.png`
- `reports/day9_qcrcl_model_comparison.png`
"""
    (REPORTS_DIR / "day9_qcrcl_evaluation.md").write_text(eval_md, encoding="utf-8")
    print(f"Day 9 Evaluation complete! ML Acc={m_ml['accuracy']:.4f}, F1={m_ml['f1_score']:.4f}, MismatchRec={m_ml['mismatch_recall']:.4f}")
    print(f"Rule Acc={m_rule['accuracy']:.4f}, F1={m_rule['f1_score']:.4f} | URL-Only proxy Acc={m_url['accuracy']:.4f}")
    print(f"Saved report: {REPORTS_DIR / 'day9_qcrcl_evaluation.md'}")


if __name__ == "__main__":
    main()
