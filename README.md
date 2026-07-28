# CCFD

Credit card fraud detection on the [ULB/Kaggle creditcardfraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Contents

- `CCFD_decisionTrees.ipynb` — Colab notebook: downloads the dataset, EDA, feature engineering, and model comparison.
- `ccfd_pipeline.py` — standalone script version of the same pipeline (no Colab-specific code).

## Pipeline

1. **EDA** — class distribution, `Amount`/`Time` distributions by class, correlation of `V1`-`V28` with `Class`.
2. **Feature engineering** — `StandardScaler` → `PCA` (10 components) → stratified 80/20 train/test split → `SMOTE` applied to the training set only.
3. **Models** — Decision Tree, Random Forest, and XGBoost, each run with and without SMOTE, scored on ROC-AUC and PR-AUC (average precision).

## Usage

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
python ccfd_pipeline.py
```

Requires `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, and `imbalanced-learn`.
