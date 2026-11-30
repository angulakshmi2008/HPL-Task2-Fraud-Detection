"""Dataset download, loading, and exploratory inspection for Task 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Union

import pandas as pd
from sklearn.datasets import fetch_openml

OPENML_CREDITCARD_DATA_ID = 1597


def download_creditcard_dataset(
    output_csv: Union[str, Path] = "data/creditcard.csv",
    force: bool = False,
) -> Path:
    """Download the public ULB Credit Card Fraud dataset from OpenML (data_id=1597)."""
    out_path = Path(output_csv)
    if out_path.exists() and not force:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = fetch_openml(data_id=OPENML_CREDITCARD_DATA_ID, as_frame=True, parser="auto")
    df = dataset.frame.copy()
    if "Class" not in df.columns:
        raise ValueError("Expected 'Class' target column in OpenML dataset 1597.")

    df["Class"] = df["Class"].astype(int)
    df.to_csv(out_path, index=False)
    return out_path


def load_fraud_dataset(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load the credit card fraud CSV and validate schema and target values."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run 'python src/download_data.py' first."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a 'Class' column (0=Legitimate, 1=Fraud).")

    df["Class"] = df["Class"].astype(int)
    unique_classes = set(df["Class"].unique().tolist())
    if not unique_classes.issubset({0, 1}):
        raise ValueError(f"Unexpected target labels in 'Class': {unique_classes}")

    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Summarize dimensions, feature types, missing values, duplicates, and class balance."""
    class_counts = df["Class"].value_counts().sort_index().to_dict()
    total_rows = int(df.shape[0])
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = (fraud_count / total_rows * 100.0) if total_rows else 0.0

    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    dtypes_summary = {col: str(dtype) for col, dtype in df.dtypes.items()}

    return {
        "n_rows": total_rows,
        "n_columns": int(df.shape[1]),
        "feature_columns": [col for col in df.columns if col != "Class"],
        "target_column": "Class",
        "total_missing_values": int(df.isna().sum().sum()),
        "missing_by_column": missing_per_col,
        "duplicate_rows": int(df.duplicated().sum()),
        "class_distribution": {
            "0_legitimate": legit_count,
            "1_fraud": fraud_count,
            "fraud_percentage": round(fraud_pct, 4),
            "imbalance_ratio_legit_to_fraud": round(legit_count / fraud_count, 2)
            if fraud_count > 0
            else None,
        },
        "dtypes": dtypes_summary,
    }


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and binary target vector y."""
    if "Class" not in df.columns:
        raise ValueError("Missing 'Class' target column.")
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y


def save_inspection_summary(summary: Dict[str, object], output_path: Union[str, Path]) -> Path:
    """Persist dataset inspection summary to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out
