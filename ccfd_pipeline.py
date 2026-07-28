"""Credit card fraud detection: EDA, feature engineering, and model comparison.

Expects data/creditcard.csv (mlg-ulb/creditcardfraud from Kaggle).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

DATA_PATH = "data/creditcard.csv"


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def run_eda(df):
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum().sum())

    class_counts = df["Class"].value_counts()
    class_pct = df["Class"].value_counts(normalize=True) * 100
    print("\nClass distribution:\n", class_counts)
    print("\nClass distribution (%):\n", class_pct)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(class_counts.index.astype(str), class_counts.values)
    axes[0].set_title("Class distribution (count)")
    axes[0].set_yscale("log")

    for cls in df["Class"].unique():
        axes[1].hist(df.loc[df["Class"] == cls, "Amount"], bins=50, alpha=0.5, label=f"Class {cls}", density=True)
    axes[1].set_title("Amount distribution by class")
    axes[1].set_xlim(0, 500)
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 4))
    for cls in df["Class"].unique():
        ax.hist(df.loc[df["Class"] == cls, "Time"], bins=50, alpha=0.5, label=f"Class {cls}", density=True)
    ax.set_title("Time distribution by class")
    ax.legend()
    plt.tight_layout()
    plt.show()

    v_cols = [c for c in df.columns if c.startswith("V")]
    corr_with_class = df[v_cols + ["Class"]].corr()["Class"].drop("Class").abs().sort_values(ascending=False)
    print("\nTop |correlation| with Class:\n", corr_with_class.head(10))

    fig, ax = plt.subplots(figsize=(8, 5))
    corr_with_class.plot(kind="bar", ax=ax)
    ax.set_title("|Correlation| of V1-V28 with Class")
    plt.tight_layout()
    plt.show()


def feature_engineering(df, n_components=10, test_size=0.2, random_state=42):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state=42):
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X_train, y_train)


def train_and_evaluate(estimator, param_grid, X_train, y_train, X_test, y_test, description):
    grid = GridSearchCV(
        estimator,
        param_grid,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    print(f"\n=== {description} ===")
    print("Best Parameters:", grid.best_params_)
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc)
    print("PR-AUC (average precision):", pr_auc)

    return {"description": description, "roc_auc": roc_auc, "pr_auc": pr_auc, "best_params": grid.best_params_}


def get_models():
    return {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {"min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [None, 10], "min_samples_leaf": [1, 2, 4]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=42, eval_metric="logloss"),
            {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
        ),
    }


def run_model_comparison(X_train, X_test, y_train, y_test):
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    results = []
    for name, (estimator, param_grid) in get_models().items():
        results.append(
            train_and_evaluate(estimator, param_grid, X_train, y_train, X_test, y_test, f"{name} - Without SMOTE")
        )
        results.append(
            train_and_evaluate(estimator, param_grid, X_train_sm, y_train_sm, X_test, y_test, f"{name} - With SMOTE")
        )

    results_df = pd.DataFrame(results)
    print("\n=== Summary ===")
    print(results_df[["description", "roc_auc", "pr_auc"]])
    return results_df


def main():
    df = load_data()
    run_eda(df)
    X_train, X_test, y_train, y_test = feature_engineering(df)
    run_model_comparison(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
