"""Inference script for predicting fraud on new credit card transactions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Union

import joblib
import pandas as pd


def load_model_bundle(model_path: Union[str, Path]) -> Dict[str, Any]:
    """Load serialized model bundle containing pipeline and feature metadata."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run 'python src/train.py' first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_names" not in bundle:
        raise ValueError("Invalid model bundle format.")
    return bundle


def predict_transactions(
    records: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    model_path: Union[str, Path] = Path("models/fraud_model.joblib"),
    threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """Score one or more transaction records and return fraud predictions + probabilities."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1.")

    bundle = load_model_bundle(model_path)
    feature_names: List[str] = bundle["feature_names"]
    pipeline = bundle["pipeline"]

    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        if not records:
            raise ValueError("Input transaction list cannot be empty.")
        df = pd.DataFrame(records)
    elif isinstance(records, pd.DataFrame):
        if records.empty:
            raise ValueError("Input DataFrame cannot be empty.")
        df = records.copy()
    else:
        raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")

    missing_cols = [col for col in feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    X = df[feature_names].apply(pd.to_numeric, errors="raise")
    probs = pipeline.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    results: List[Dict[str, Any]] = []
    for idx, (pred, prob) in enumerate(zip(preds, probs)):
        results.append(
            {
                "transaction_index": idx,
                "predicted_class": int(pred),
                "predicted_label": "Fraud" if int(pred) == 1 else "Legitimate",
                "fraud_probability": round(float(prob), 6),
                "threshold": threshold,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict credit card fraud on new transactions.")
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to CSV containing transaction feature columns.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/fraud_model.joblib",
        help="Path to saved model bundle.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold on fraud probability (default: 0.5).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    predictions = predict_transactions(df, model_path=args.model_path, threshold=args.threshold)
    print(json.dumps(predictions[:10], indent=2))
    if len(predictions) > 10:
        print(f"... ({len(predictions)} total transactions scored)")


if __name__ == "__main__":
    main()
