# Task 2 — Credit Card Fraud Detection

## 1. Internship Task Objective
Build an end-to-end supervised machine learning classification pipeline to identify potentially fraudulent credit card transactions under severe class imbalance, using leak-free preprocessing, stratified evaluation, model persistence, and a CLI prediction script.

## 2. Problem Statement
Credit card fraud accounts for a tiny fraction of all transactions (`0.1727%` in this dataset). A naive classifier that predicts every transaction as legitimate achieves `99.83%` accuracy while catching **zero** fraud. The goal is to detect the minority fraud class (`Class = 1`) with strong Precision, Recall, F1-score, ROC-AUC, and PR-AUC while strictly preventing data leakage.

## 3. Technologies Used
- **Python 3.13**
- **Pandas & NumPy** — data loading, inspection, and schema validation
- **Scikit-learn** — stratified splitting, `SimpleImputer`, `RobustScaler`, `RandomForestClassifier`, evaluation metrics
- **Imbalanced-learn (`imblearn`)** — `SMOTE` integrated inside an `ImbPipeline` (applied only to training data)
- **Matplotlib & Seaborn** — class distribution, confusion matrix, ROC/PR curves, feature importance plots
- **Joblib** — saving and loading the trained pipeline bundle
- **Pytest** — automated pipeline and prediction validation tests

## 4. Dataset Information and Source
- **Source:** Public ULB Credit Card Fraud Detection dataset fetched reproducibly via OpenML (`data_id=1597`) in `src/download_data.py`
- **Dimensions:** `284,807` rows × `30` columns (`29` numeric features + `Class` target)
- **Features:** `V1`–`V28` (PCA-transformed anonymized features, `float64`) and `Amount` (`float64`)
- **Target (`Class`):** `0` = Legitimate (`284,315` rows, `99.8273%`), `1` = Fraud (`492` rows, `0.1727%`), imbalance ratio `577.88 : 1`
- **Missing values:** `0` across all columns
- **Duplicate rows:** `9,144` exact rows noted during inspection

> Raw `data/creditcard.csv` is excluded from Git via `.gitignore` to avoid committing a large raw CSV; run `python src\download_data.py` to fetch it locally. A tiny 5-row `data/sample_transactions.csv` is included for quick CLI inference demos.

## 5. Project Structure
```text
Task2_Fraud_Detection/
├── data/
│   └── sample_transactions.csv       # 5-row sample for CLI prediction testing
├── models/
│   └── fraud_model.joblib            # Trained preprocessing + SMOTE + RF bundle (2.09 MB)
├── notebooks/
│   └── fraud_detection_eda.ipynb     # EDA & evaluation summary notebook
├── results/
│   ├── class_distribution.png        # Log-scale class imbalance plot
│   ├── confusion_matrix.png          # Untouched test-set confusion matrix
│   ├── dataset_inspection.json       # Automated dataset summary
│   ├── evaluation_metrics.json       # Candidate tuning & untouched test metrics
│   ├── feature_importance.png        # Top 15 Gini feature importances
│   └── roc_pr_curves.png             # ROC and Precision-Recall curves
├── src/
│   ├── data_loader.py                # OpenML download, validation, inspection
│   ├── download_data.py              # CLI dataset downloader
│   ├── evaluate.py                   # Metrics computation and plotting
│   ├── predict.py                    # CLI & importable transaction scorer
│   └── train.py                      # Leak-free stratified training & selection
├── tests/
│   └── test_fraud_pipeline.py        # Automated tests (3 tests)
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Installation Instructions
From the `Task2_Fraud_Detection` project root:

```powershell
# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## 7. Execution Instructions
```powershell
# 1. Download and inspect the dataset
python src\download_data.py

# 2. Train, select best imbalance strategy, evaluate on untouched test split, and save model
python src\train.py

# 3. Predict on new transactions
python src\predict.py --input-csv data\sample_transactions.csv

# 4. Run automated tests
pytest -v
```

## 8. Methodology & Leakage Prevention
1. **Stratified Split First:** `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` separates `227,845` training rows (`394` frauds) from `56,962` untouched test rows (`98` frauds) **before** any scaling or resampling.
2. **Leak-Free Preprocessing:** `SimpleImputer(strategy="median")` and `RobustScaler()` (chosen for robustness to large transaction `Amount` outliers) are fit strictly inside training pipelines.
3. **Imbalance Handling & Tuning:** Three Random Forest strategies are compared on a `20%` internal stratified validation split of `X_train` only (ranked by **PR-AUC**, then **F1**):
   - `rf_balanced_depth14` (`class_weight="balanced"`)
   - `rf_balanced_subsample_depth18` (`class_weight="balanced_subsample"`)
   - `smote_rf_depth14` (`SMOTE(sampling_strategy=0.1)` inside `ImbPipeline` + `RandomForestClassifier`)
4. **Why Random Forest (and not XGBoost here):** Random Forest provides strong non-linear decision boundaries, feature importance interpretability, and reliable CPU execution without requiring extra native runtime dependencies.

## 9. Model Explanation & Key ML Concepts
- **Why Accuracy Is Misleading:** With `99.83%` legitimate transactions, accuracy hides minority-class failures. **PR-AUC** (Precision-Recall AUC) and **F1-score** directly measure fraud detection quality.
- **False Positives (FP = 18):** Legitimate transactions flagged as fraud. They cause customer inconvenience (card blocks or verification alerts).
- **False Negatives (FN = 14):** Actual fraudulent transactions missed by the model. They cause direct financial loss.
- **Threshold Trade-off:** `src/predict.py` supports `--threshold` (default `0.5`) so operations teams can tune the precision/recall balance.

## 10. Actual Results and Metrics

### Validation Comparison (Internal Split of `X_train` Only)
| Candidate Pipeline | Val PR-AUC | Val F1 | Val Precision | Val Recall | Fit Time |
|---|---:|---:|---:|---:|---:|
| `rf_balanced_depth14` | 0.7908 | 0.8158 | 0.8493 | 0.7848 | 15.52s |
| `rf_balanced_subsample_depth18` | 0.8074 | 0.8194 | 0.9077 | 0.7468 | 31.24s |
| **`smote_rf_depth14` (Selected)** | **0.8163** | **0.8212** | 0.8611 | 0.7848 | 36.41s |

### Final Evaluation on Untouched Test Set (`56,962` Transactions, `98` Frauds)
| Metric | Value |
|---|---:|
| Accuracy | `0.999438` |
| Precision (Fraud Class 1) | `0.8235` |
| Recall (Fraud Class 1) | `0.8571` |
| F1-Score (Fraud Class 1) | `0.8400` |
| ROC-AUC | `0.9804` |
| PR-AUC | `0.8788` |

Confusion Matrix:
- **True Negatives (TN):** `56,846`
- **False Positives (FP):** `18`
- **False Negatives (FN):** `14`
- **True Positives (TP):** `84`

## 11. Visual Results
Generated in `results/`:
- `results/class_distribution.png`
- `results/confusion_matrix.png`
- `results/roc_pr_curves.png`
- `results/feature_importance.png`

## 12. Limitations
1. Features `V1`–`V28` are PCA-anonymized, limiting domain-specific feature engineering (such as merchant category or velocity features).
2. Static threshold (`0.5`) may need periodic recalibration as fraud patterns drift over time.

## 13. Future Improvements
- Threshold optimization on a validation split using business cost weights (cost of FP alert vs. FN fraud loss).
- Compare gradient-boosted trees (e.g., `HistGradientBoostingClassifier` or `XGBoost`) with probability calibration.

## 14. Troubleshooting
- **OpenML download timeout:** Re-run `python src\download_data.py` or manually place `creditcard.csv` inside `data/`.
- **Missing model error in `predict.py`:** Run `python src\train.py` first to generate `models\fraud_model.joblib`.
