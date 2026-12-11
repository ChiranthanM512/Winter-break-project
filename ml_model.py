"""Leakage-free Scikit-learn placement prediction pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ingestion_agent import BRANCH_MAP

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "Placement_Data_Full_Class.csv"

NUMERIC_FEATURES = [
    "cgpa",
    "tenth_pct",
    "twelfth_pct",
    "etest_pct",
    "mba_pct",
    "internships_count",
]
CATEGORICAL_FEATURES = ["branch", "specialisation"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXCLUDED_LEAKAGE_COLUMNS = {
    "reg_no",
    "sl_no",
    "student_name",
    "company_name",
    "job_role",
    "salary_lpa",
    "salary",
}


def prepare_training_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Normalize Kaggle or DB records into strictly pre-placement features and binary target."""
    work = df.copy()

    # Map raw Kaggle columns if present
    if "cgpa" not in work.columns and "degree_p" in work.columns:
        work["cgpa"] = pd.to_numeric(work["degree_p"], errors="coerce") / 10.0
    else:
        work["cgpa"] = pd.to_numeric(work.get("cgpa"), errors="coerce")
        work.loc[work["cgpa"] > 10.0, "cgpa"] = work.loc[work["cgpa"] > 10.0, "cgpa"] / 10.0

    if "tenth_pct" not in work.columns and "ssc_p" in work.columns:
        work["tenth_pct"] = pd.to_numeric(work["ssc_p"], errors="coerce")
    else:
        work["tenth_pct"] = pd.to_numeric(work.get("tenth_pct"), errors="coerce")

    if "twelfth_pct" not in work.columns and "hsc_p" in work.columns:
        work["twelfth_pct"] = pd.to_numeric(work["hsc_p"], errors="coerce")
    else:
        work["twelfth_pct"] = pd.to_numeric(work.get("twelfth_pct"), errors="coerce")

    if "etest_pct" not in work.columns and "etest_p" in work.columns:
        work["etest_pct"] = pd.to_numeric(work["etest_p"], errors="coerce")
    else:
        work["etest_pct"] = pd.to_numeric(work.get("etest_pct"), errors="coerce")

    if "mba_pct" not in work.columns and "mba_p" in work.columns:
        work["mba_pct"] = pd.to_numeric(work["mba_p"], errors="coerce")
    else:
        work["mba_pct"] = pd.to_numeric(work.get("mba_pct"), errors="coerce")

    if "internships_count" not in work.columns and "workex" in work.columns:
        work["internships_count"] = (
            work["workex"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
        )
    else:
        work["internships_count"] = (
            pd.to_numeric(work.get("internships_count"), errors="coerce").fillna(0).astype(int)
        )

    if "branch" not in work.columns and "degree_t" in work.columns:
        work["branch"] = (
            work["degree_t"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(lambda v: BRANCH_MAP.get(v, v))
        )
    else:
        work["branch"] = work.get("branch", "Other Streams").fillna("Other Streams").astype(str)

    if "specialisation" not in work.columns:
        work["specialisation"] = "Mkt&HR"
    else:
        work["specialisation"] = work["specialisation"].fillna("Unspecified").astype(str)

    # Target column
    status_col = "placement_status" if "placement_status" in work.columns else "status"
    if status_col not in work.columns:
        raise ValueError("Dataset must contain 'status' or 'placement_status' column.")

    y = (
        work[status_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["placed", "selected", "yes", "1"])
        .astype(int)
    )

    # Strictly select only pre-placement features (zero leakage)
    X = work[ALL_FEATURES].copy()
    return X, y


def build_pipeline() -> Pipeline:
    """Create the ColumnTransformer + RandomForestClassifier pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=4,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _format_feature_name(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        return raw_name.replace("num__", "")
    if raw_name.startswith("cat__"):
        return raw_name.replace("cat__", "").replace("_", " = ", 1)
    return raw_name


def train_and_evaluate(df: pd.DataFrame | None = None, dataset_path: Path | str = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    """Train leakage-free placement classifier with 80/20 stratified split and return metrics."""
    if df is None:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. Please place Placement_Data_Full_Class.csv in the workspace."
            )
        df = pd.read_csv(path)

    X, y = prepare_training_dataframe(df)
    if len(X) < 10 or y.nunique() < 2:
        raise ValueError("Need at least 10 samples with both Placed and Unplaced classes to train.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    fi_df = (
        pd.DataFrame(
            {
                "feature": [_format_feature_name(f) for f in feature_names],
                "importance": np.round(importances, 4),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "pipeline": pipeline,
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "labels": ["Unplaced", "Placed"],
        "feature_importances": fi_df,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "excluded_columns": sorted(EXCLUDED_LEAKAGE_COLUMNS),
    }


def predict_single_student(pipeline: Pipeline, student_features: dict[str, Any]) -> dict[str, Any]:
    """Run placement inference for a single student profile."""
    row = {
        "cgpa": float(student_features.get("cgpa", 7.0)),
        "tenth_pct": float(student_features.get("tenth_pct", 70.0)),
        "twelfth_pct": float(student_features.get("twelfth_pct", 70.0)),
        "etest_pct": float(student_features.get("etest_pct", 70.0)),
        "mba_pct": float(student_features.get("mba_pct", 65.0)),
        "internships_count": int(student_features.get("internships_count", 0)),
        "branch": str(student_features.get("branch", "Computer Science")),
        "specialisation": str(student_features.get("specialisation", "Mkt&HR")),
    }
    input_df = pd.DataFrame([row], columns=ALL_FEATURES)
    probs = pipeline.predict_proba(input_df)[0]
    pred_class = int(pipeline.predict(input_df)[0])
    return {
        "prediction": "Placed" if pred_class == 1 else "Unplaced",
        "probability_unplaced": round(float(probs[0]) * 100.0, 2),
        "probability_placed": round(float(probs[1]) * 100.0, 2),
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== Placement Prediction Model Evaluation (80/20 Stratified Split) ===")
    print(f"Train samples : {results['train_size']} | Test samples : {results['test_size']}")
    print(f"Test Accuracy : {results['accuracy_pct']:.2f}%")
    print(f"Precision     : {results['precision']:.4f}")
    print(f"Recall        : {results['recall']:.4f}")
    print(f"F1-Score      : {results['f1_score']:.4f}")
    print(f"Confusion Matrix (rows=Actual [Unplaced, Placed], cols=Pred): {results['confusion_matrix']}")
    print("\nTop Feature Importances:")
    print(results["feature_importances"].head(10).to_string(index=False))
