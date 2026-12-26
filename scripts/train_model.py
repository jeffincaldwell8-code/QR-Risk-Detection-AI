"""CLI script to train, evaluate, compare, and save Day 4 baseline ML models.

Usage:
    py scripts/train_model.py
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
)
from modules.ml_trainer import (
    FEATURE_COLUMNS,
    MODEL_VERSION,
    RANDOM_STATE,
    build_candidate_pipelines,
    evaluate_pipeline,
    generate_evaluation_plots_and_report,
    load_and_validate_splits,
    run_https_ablation,
    save_model_artifacts,
    select_best_model,
)

TRAIN_CSV = PROJECT_ROOT / "data" / "train" / "train_features.csv"
TEST_CSV = PROJECT_ROOT / "data" / "test" / "test_features.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    print("[1/5] Loading and validating Day 3 train/test splits...")
    X_train, y_train, X_test, y_test, split_info = load_and_validate_splits(TRAIN_CSV, TEST_CSV)
    print(
        f"      Train: {split_info['train_rows']:,} | Test: {split_info['test_rows']:,} | "
        f"Features: {split_info['feature_count']} | Overlap: {split_info['duplicate_overlap_count']}"
    )

    print("[2/5] Training and evaluating baseline ML models...")
    candidates = build_candidate_pipelines(random_state=RANDOM_STATE)
    fitted_pipelines = {}
    results = {}
    confusion_matrices = {}

    for name, pipeline in candidates.items():
        print(f"      -> Training {name}...")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_secs = time.perf_counter() - t0

        metrics, cm = evaluate_pipeline(name, pipeline, X_test, y_test, train_secs)
        fitted_pipelines[name] = pipeline
        results[name] = metrics
        confusion_matrices[name] = cm

        print(
            f"         Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} | "
            f"Rec={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | "
            f"AUC={metrics['roc_auc']:.4f} | FPR={metrics['false_positive_rate']:.4f} | "
            f"Train={metrics['train_time_seconds']:.2f}s"
        )

    print("[3/5] Selecting best baseline model...")
    selected_name, selection_reason = select_best_model(results)
    print(f"      {selection_reason}")

    print("[4/5] Running HTTPS/scheme ablation check on selected model family...")
    ablation = run_https_ablation(
        selected_name,
        X_train,
        y_train,
        X_test,
        y_test,
        random_state=RANDOM_STATE,
    )
    print(
        f"      Ablation ({ablation['model_name']}): "
        f"Acc={ablation['accuracy']:.4f} | Rec={ablation['recall']:.4f} | "
        f"F1={ablation['f1_score']:.4f} | AUC={ablation['roc_auc']:.4f}"
    )

    print("[5/5] Saving model artifact, metadata JSON, plots, and evaluation report...")
    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model_name": selected_name,
        "selection_reason": selection_reason,
        "dataset_used": "PhiUSIIL Phishing URL Dataset (UCI ID 967)",
        "label_mapping": {"0": "Benign", "1": "Phishing"},
        "feature_names": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "split_info": split_info,
        "evaluation_metrics": results[selected_name],
        "all_model_results": results,
        "https_ablation": ablation,
        "is_final_qcrcl_model": False,
    }
    model_path, meta_path = save_model_artifacts(
        fitted_pipelines[selected_name],
        metadata,
        MODELS_DIR,
    )
    report_outputs = generate_evaluation_plots_and_report(
        results=results,
        confusion_matrices=confusion_matrices,
        selected_model_name=selected_name,
        selection_reason=selection_reason,
        split_info=split_info,
        ablation_metrics=ablation,
        reports_dir=REPORTS_DIR,
    )
    print(f"      Model saved: {model_path} ({metadata['model_file_size_mb']} MB)")
    print(f"      Metadata saved: {meta_path}")
    print(f"      Report saved: {report_outputs['report_md']}")
    print("Day 4 training & evaluation complete.")


if __name__ == "__main__":
    main()
