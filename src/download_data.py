"""CLI entry point to download and inspect the Credit Card Fraud dataset."""

from __future__ import annotations

import json
from pathlib import Path

from data_loader import download_creditcard_dataset, inspect_dataset, load_fraud_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "creditcard.csv"
    print(f"Checking dataset at {csv_path}...")
    download_creditcard_dataset(csv_path)
    df = load_fraud_dataset(csv_path)
    summary = inspect_dataset(df)
    print("Dataset downloaded and verified successfully:")
    print(json.dumps(summary["class_distribution"], indent=2))


if __name__ == "__main__":
    main()
