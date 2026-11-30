"""Training, tuning, and evaluation pipeline for Task 2: Credit Card Fraud Detection.

Strict leakage prevention:
- Stratified train/test split is performed first before any scaling or SMOTE.
- Scaling (RobustScaler) and optional SMOTE live inside Pipeline objects.
- Model comparison/tuning uses a stratified validation split inside X_train only.
- The final chosen model is evaluated once on the untouched X_test set.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from data_loader import (
    download_creditcard_dataset,
    inspect_dataset,
    load_fraud_dataset,
    save_inspection_summary,
    split_features_target,
)
from evaluate import (
    evaluate_classifier,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_and_pr_curves,
)

RANDOM_STATE = 42


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, object]:
    """Construct candidate preprocessing + imbalanced Random Forest pipelines."""
    candidates: Dict[str, object] = {
        "rf_balanced_depth14": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=14,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "rf_balanced_subsample_depth18": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=18,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "smote_rf_depth14": ImbPipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("smote", SMOTE(sampling_strategy=0.1, random_state=random_state)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=14,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return candidates


def select_best_candidate(
    X_train,
    y_train,
    random_state: int = RANDOM_STATE,
) -> Tuple[str, List[Dict[str, object]]]:
    """Compare candidates on an internal stratified validation split of X_train only."""
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=random_state,
        stratify=y_train,
    )

    candidates = build_candidate_pipelines(random_state=random_state)
    results: List[Dict[str, object]] = []

    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_subtrain, y_subtrain)
        elapsed = time.perf_counter() - t0

        y_val_pred = pipe.predict(X_val)
        y_val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pr_auc = float(average_precision_score(y_val, y_val_prob))
        val_f1 = float(f1_score(y_val, y_val_pred, pos_label=1, zero_division=0))
        val_precision = float(precision_score(y_val, y_val_pred, pos_label=1, zero_division=0))
        val_recall = float(recall_score(y_val, y_val_pred, pos_label=1, zero_division=0))

        record = {
            "candidate": name,
            "val_pr_auc": round(val_pr_auc, 6),
            "val_f1": round(val_f1, 6),
            "val_precision": round(val_precision, 6),
            "val_recall": round(val_recall, 6),
            "fit_seconds": round(elapsed, 2),
        }
        results.append(record)
        print(
            f"  [{name}] val PR-AUC={val_pr_auc:.4f}, F1={val_f1:.4f}, "
            f"Prec={val_precision:.4f}, Rec={val_recall:.4f} ({elapsed:.1f}s)"
        )

    best = max(results, key=lambda r: (r["val_pr_auc"], r["val_f1"]))
    return str(best["candidate"]), results


def run_training_pipeline(
    project_root: Path | None = None,
    data_path: Path | None = None,
) -> Dict[str, object]:
    """Execute end-to-end fraud detection training, evaluation, and serialization."""
    root = project_root or Path(__file__).resolve().parent.parent
    csv_path = data_path or (root / "data" / "creditcard.csv")
    models_dir = root / "models"
    results_dir = root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Task 2: Credit Card Fraud Detection Pipeline ===")
    if not csv_path.exists():
        print(f"Downloading public dataset to {csv_path}...")
        download_creditcard_dataset(csv_path)

    df = load_fraud_dataset(csv_path)
    inspection = inspect_dataset(df)
    save_inspection_summary(inspection, results_dir / "dataset_inspection.json")
    print(
        f"Dataset shape: {inspection['n_rows']:,} rows x {inspection['n_columns']} columns | "
        f"Missing: {inspection['total_missing_values']} | "
        f"Fraud cases: {inspection['class_distribution']['1_fraud']} "
        f"({inspection['class_distribution']['fraud_percentage']}%)"
    )

    X, y = split_features_target(df)
    plot_class_distribution(y, results_dir / "class_distribution.png")

    # Stratified split BEFORE any preprocessing or resampling
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(
        f"Stratified Split -> Train: {len(X_train):,} (fraud={int((y_train == 1).sum())}), "
        f"Test: {len(X_test):,} (fraud={int((y_test == 1).sum())})"
    )

    print("\nComparing imbalanced Random Forest strategies on internal validation split...")
    best_name, candidate_results = select_best_candidate(X_train, y_train, RANDOM_STATE)
    print(f"Selected best pipeline: {best_name}")

    # Refit winning pipeline on full training split
    final_pipeline = build_candidate_pipelines(RANDOM_STATE)[best_name]
    t0 = time.perf_counter()
    final_pipeline.fit(X_train, y_train)
    refit_seconds = round(time.perf_counter() - t0, 2)

    # Evaluate ONCE on untouched test split
    test_metrics, y_test_prob, cm = evaluate_classifier(final_pipeline, X_test, y_test)
    print("\n=== Untouched Test Set Evaluation ===")
    print(f"Accuracy:  {test_metrics['accuracy']:.6f} (note: misleading alone under imbalance)")
    print(f"Precision: {test_metrics['precision_fraud']:.4f}")
    print(f"Recall:    {test_metrics['recall_fraud']:.4f}")
    print(f"F1-Score:  {test_metrics['f1_fraud']:.4f}")
    print(f"ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {test_metrics['pr_auc']:.4f}")
    print(f"Confusion Matrix [TN, FP, FN, TP]: {test_metrics['confusion_matrix']}")

    # Save visualizations
    plot_confusion_matrix(cm, results_dir / "confusion_matrix.png")
    plot_roc_and_pr_curves(
        y_test,
        y_test_prob,
        test_metrics["roc_auc"],
        test_metrics["pr_auc"],
        results_dir / "roc_pr_curves.png",
    )
    plot_feature_importance(
        final_pipeline,
        list(X.columns),
        results_dir / "feature_importance.png",
    )

    # Save trained pipeline bundle
    model_bundle = {
        "pipeline": final_pipeline,
        "model_name": best_name,
        "feature_names": list(X.columns),
        "target_names": {0: "Legitimate", 1: "Fraud"},
        "random_state": RANDOM_STATE,
    }
    model_path = models_dir / "fraud_model.joblib"
    joblib.dump(model_bundle, model_path, compress=3)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    print(f"\nSaved model bundle to {model_path.relative_to(root)} ({model_size_mb} MB)")

    summary = {
        "selected_model": best_name,
        "refit_seconds": refit_seconds,
        "model_size_mb": model_size_mb,
        "candidate_validation_results": candidate_results,
        "test_metrics": test_metrics,
        "feature_names": list(X.columns),
    }
    (results_dir / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    run_training_pipeline()
