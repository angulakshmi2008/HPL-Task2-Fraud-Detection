"""Automated tests for Task 2: Credit Card Fraud Detection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import inspect_dataset, split_features_target
from evaluate import evaluate_classifier
from predict import predict_transactions
from train import run_training_pipeline


def _make_synthetic_fraud_csv(path: Path, n_samples: int = 500) -> Path:
    """Create a small imbalanced binary CSV strictly for fast unit testing."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=29,
        n_informative=10,
        n_redundant=5,
        weights=[0.95, 0.05],
        random_state=42,
    )
    cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y
    df.to_csv(path, index=False)
    return path


def test_inspect_and_split_features_target(tmp_path: Path) -> None:
    csv_path = _make_synthetic_fraud_csv(tmp_path / "sample.csv")
    df = pd.read_csv(csv_path)
    summary = inspect_dataset(df)
    assert summary["n_rows"] == 500
    assert summary["n_columns"] == 30
    assert summary["total_missing_values"] == 0

    X, y = split_features_target(df)
    assert "Class" not in X.columns
    assert len(X) == len(y) == 500


def test_training_pipeline_save_load_and_predict(tmp_path: Path) -> None:
    # Build an isolated project directory in tmp_path so tests never touch production artifacts
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "results").mkdir()
    csv_path = _make_synthetic_fraud_csv(tmp_path / "data" / "creditcard.csv", n_samples=600)

    summary = run_training_pipeline(project_root=tmp_path, data_path=csv_path)
    model_path = tmp_path / "models" / "fraud_model.joblib"
    assert model_path.exists()
    assert (tmp_path / "results" / "confusion_matrix.png").exists()
    assert (tmp_path / "results" / "roc_pr_curves.png").exists()
    assert 0.0 <= summary["test_metrics"]["roc_auc"] <= 1.0
    assert 0.0 <= summary["test_metrics"]["pr_auc"] <= 1.0

    df = pd.read_csv(csv_path).drop(columns=["Class"]).head(3)
    preds = predict_transactions(df, model_path=model_path)
    assert len(preds) == 3
    for item in preds:
        assert item["predicted_label"] in {"Legitimate", "Fraud"}
        assert 0.0 <= item["fraud_probability"] <= 1.0


def test_prediction_input_validation(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "results").mkdir()
    csv_path = _make_synthetic_fraud_csv(tmp_path / "data" / "creditcard.csv", n_samples=300)
    run_training_pipeline(project_root=tmp_path, data_path=csv_path)
    model_path = tmp_path / "models" / "fraud_model.joblib"

    with pytest.raises(ValueError):
        predict_transactions({"V1": 0.1}, model_path=model_path)
    with pytest.raises(ValueError):
        predict_transactions([], model_path=model_path)
    with pytest.raises(ValueError):
        predict_transactions({"V1": 0.1}, model_path=model_path, threshold=1.5)
