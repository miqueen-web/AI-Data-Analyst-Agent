"""
ml_engine.py
Leakage-free Scikit-learn Machine Learning pipeline for automated
Classification and Regression model comparison and evaluation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_analyzer import detect_column_types

MODELS_DIR = Path(__file__).resolve().parent / "models"


class MLTrainingError(ValueError):
    """Raised when dataset or parameters are unsuitable for ML training."""


def suggest_task_type(df: pd.DataFrame, target_col: str) -> str:
    """Suggest 'Classification' or 'Regression' based on target column dtype & cardinality."""
    if target_col not in df.columns:
        return "Classification"
    s = df[target_col].dropna()
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "Classification"
    nunique = s.nunique()
    if nunique <= 15 and (nunique / max(len(s), 1)) < 0.2:
        return "Classification"
    return "Regression"


def get_default_feature_columns(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    """
    Return (recommended_features, excluded_columns) by automatically filtering out
    the target column, identifier columns, datetime columns, and extreme-cardinality text columns.
    """
    col_types = detect_column_types(df)
    id_cols = set(col_types["identifier"])
    dt_cols = set(col_types["datetime"])

    recommended: List[str] = []
    excluded: List[str] = []

    for col in df.columns:
        if col == target_col:
            continue
        if col in id_cols:
            excluded.append(f"{col} (identifier)")
            continue
        if col in dt_cols:
            excluded.append(f"{col} (datetime)")
            continue
        if df[col].isna().all():
            excluded.append(f"{col} (all missing)")
            continue
        # Exclude free-text / high-cardinality categorical columns (>50 unique categories)
        if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            if df[col].nunique(dropna=True) > 50:
                excluded.append(f"{col} (high cardinality >50)")
                continue
        recommended.append(col)

    return recommended, excluded


def _build_preprocessor(
    X_train: pd.DataFrame, scale_numeric: bool
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Create a ColumnTransformer inside the Pipeline so scaling/imputation fit on train only."""
    num_cols = [
        c
        for c in X_train.columns
        if pd.api.types.is_numeric_dtype(X_train[c]) and not pd.api.types.is_bool_dtype(X_train[c])
    ]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_transformer = Pipeline(steps=num_steps)

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_transformer, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_transformer, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, num_cols, cat_cols


def _build_classification_explanation(
    best_row: Dict[str, Any],
    all_rows: List[Dict[str, Any]],
    class_distribution: Dict[str, int],
    n_train: int,
    n_test: int,
) -> str:
    """Explain best classifier performance while guarding against accuracy-only overclaims."""
    total_samples = sum(class_distribution.values())
    majority_count = max(class_distribution.values()) if class_distribution else 0
    majority_baseline = (majority_count / total_samples) if total_samples > 0 else 0.0

    lines = [
        f"**Best Model:** `{best_row['Model']}` achieved the highest weighted F1-score "
        f"(**{best_row['F1-Score']:.4f}**) with Accuracy = **{best_row['Accuracy']:.4f}**, "
        f"Precision = **{best_row['Precision']:.4f}**, and Recall = **{best_row['Recall']:.4f}** "
        f"on the held-out test set ({n_test} samples; {n_train} training samples)."
    ]

    if majority_baseline >= 0.65:
        lines.append(
            f"**Class Imbalance Warning:** The majority class makes up **{majority_baseline * 100:.1f}%** "
            "of the data. Accuracy alone can be misleading on imbalanced targets—always inspect "
            "Precision, Recall, F1-score, and the Confusion Matrix together."
        )
    else:
        lines.append(
            "**Reliability Note:** Accuracy alone is never sufficient to judge model reliability. "
            "Verify Precision, Recall, F1-score, and per-class errors in the Confusion Matrix before deployment."
        )

    if abs(best_row["Accuracy"] - best_row["F1-Score"]) > 0.05:
        lines.append(
            "Notice the gap between Accuracy and weighted F1-score, which indicates uneven "
            "performance across classes."
        )

    if len(all_rows) > 1:
        runner_up = all_rows[1]
        lines.append(
            f"Runner-up: `{runner_up['Model']}` (F1-score: {runner_up['F1-Score']:.4f}, "
            f"Accuracy: {runner_up['Accuracy']:.4f})."
        )
    return "\n\n".join(lines)


def _build_regression_explanation(
    best_row: Dict[str, Any],
    all_rows: List[Dict[str, Any]],
    target_std: float,
    n_train: int,
    n_test: int,
) -> str:
    """Explain best regressor performance with error-scale context."""
    lines = [
        f"**Best Model:** `{best_row['Model']}` achieved the highest $R^2$ score "
        f"(**{best_row['R2 Score']:.4f}**) with RMSE = **{best_row['RMSE']:.4f}** and "
        f"MAE = **{best_row['MAE']:.4f}** on the held-out test set ({n_test} samples; {n_train} training samples)."
    ]

    if target_std > 0:
        ratio = best_row["RMSE"] / target_std
        lines.append(
            f"Compared to the target's standard deviation ({target_std:.4f}), the RMSE ratio is "
            f"**{ratio:.2f}** (lower than 1.0 means the model beats a constant-mean baseline)."
        )

    if best_row["R2 Score"] < 0.3:
        lines.append(
            "**Reliability Caution:** An $R^2$ below 0.30 indicates weak explanatory power; "
            "consider feature engineering, non-linear transformations, or collecting additional predictive features."
        )

    if len(all_rows) > 1:
        runner_up = all_rows[1]
        lines.append(
            f"Runner-up: `{runner_up['Model']}` ($R^2$: {runner_up['R2 Score']:.4f}, "
            f"RMSE: {runner_up['RMSE']:.4f})."
        )
    return "\n\n".join(lines)


def train_and_evaluate_models(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    feature_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_best_model: bool = True,
) -> Dict[str, Any]:
    """
    Train and compare 4 Scikit-learn models inside leakage-free Pipelines.

    Classification: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
    Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor
    """
    if df is None or df.empty:
        raise MLTrainingError("Dataset is empty.")
    if target_col not in df.columns:
        raise MLTrainingError(f"Target column '{target_col}' not found in dataset.")

    task = task_type.strip().title()
    if task not in {"Classification", "Regression"}:
        raise MLTrainingError("Task type must be 'Classification' or 'Regression'.")

    if feature_cols is None:
        feature_cols, excluded_cols = get_default_feature_columns(df, target_col)
    else:
        feature_cols = [c for c in feature_cols if c in df.columns and c != target_col]
        excluded_cols = [c for c in df.columns if c not in feature_cols and c != target_col]

    if not feature_cols:
        raise MLTrainingError(
            "No usable feature columns remain after excluding target/identifiers. "
            "Please select at least one feature column."
        )

    # Drop rows with missing target (never impute target labels!)
    work_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if len(work_df) < 20:
        raise MLTrainingError(
            f"Only {len(work_df)} non-null rows available for training. At least 20 rows are recommended."
        )

    X = work_df[feature_cols].copy()
    # Convert boolean columns cleanly to int for uniform sklearn handling
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(int)

    y_raw = work_df[target_col]

    if task == "Classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        if len(class_names) < 2:
            raise MLTrainingError("Classification requires at least 2 distinct classes in the target column.")
        if len(class_names) > 50:
            raise MLTrainingError(
                f"Target column '{target_col}' has {len(class_names)} unique classes, which looks like "
                "a continuous or identifier column. Switch to Regression or choose a categorical target."
            )

        class_counts = pd.Series(y).value_counts()
        can_stratify = class_counts.min() >= 2 and (len(y) * test_size) >= len(class_names)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if can_stratify else None,
        )

        models_spec = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state), True),
            ("Decision Tree", DecisionTreeClassifier(random_state=random_state), False),
            ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1), False),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=random_state), False),
        ]

        results: List[Dict[str, Any]] = []
        pipelines: Dict[str, Pipeline] = {}
        confusion_matrices: Dict[str, np.ndarray] = {}

        for name, estimator, needs_scaling in models_spec:
            preprocessor, num_cols, cat_cols = _build_preprocessor(X_train, scale_numeric=needs_scaling)
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
            rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
            f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
            cm = confusion_matrix(y_test, preds, labels=list(range(len(class_names))))

            results.append(
                {
                    "Model": name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                }
            )
            pipelines[name] = pipe
            confusion_matrices[name] = cm

        # Rank primarily by F1-score (safer than accuracy alone)
        results.sort(key=lambda r: (r["F1-Score"], r["Accuracy"]), reverse=True)
        best_model_name = results[0]["Model"]
        best_pipeline = pipelines[best_model_name]

        class_dist = {
            class_names[idx]: int(cnt) for idx, cnt in pd.Series(y).value_counts().items()
        }
        explanation = _build_classification_explanation(
            results[0], results, class_dist, len(X_train), len(X_test)
        )

    else:
        if not pd.api.types.is_numeric_dtype(y_raw) or pd.api.types.is_bool_dtype(y_raw):
            y_num = pd.to_numeric(y_raw, errors="coerce")
            if y_num.isna().mean() > 0.2:
                raise MLTrainingError(
                    f"Target column '{target_col}' is non-numeric and cannot be used for Regression."
                )
            valid_mask = y_num.notna()
            X = X.loc[valid_mask]
            y = y_num.loc[valid_mask].to_numpy(dtype=float)
        else:
            y = y_raw.to_numpy(dtype=float)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        models_spec = [
            ("Linear Regression", LinearRegression(), True),
            ("Decision Tree Regressor", DecisionTreeRegressor(random_state=random_state), False),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=150, random_state=random_state, n_jobs=-1), False),
            ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=random_state), False),
        ]

        results = []
        pipelines = {}
        confusion_matrices = {}
        class_names = []

        for name, estimator, needs_scaling in models_spec:
            preprocessor, num_cols, cat_cols = _build_preprocessor(X_train, scale_numeric=needs_scaling)
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(root_mean_squared_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))

            results.append(
                {
                    "Model": name,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2 Score": round(r2, 4),
                }
            )
            pipelines[name] = pipe

        results.sort(key=lambda r: (r["R2 Score"], -r["RMSE"]), reverse=True)
        best_model_name = results[0]["Model"]
        best_pipeline = pipelines[best_model_name]
        explanation = _build_regression_explanation(
            results[0], results, float(np.std(y_test)), len(X_train), len(X_test)
        )

    saved_model_path: Optional[str] = None
    if save_best_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_target = "".join(ch if ch.isalnum() else "_" for ch in target_col)[:30]
        model_file = MODELS_DIR / f"best_{task.lower()}_{safe_target}_{ts}.joblib"
        joblib.dump(best_pipeline, model_file)
        saved_model_path = str(model_file)

    results_df = pd.DataFrame(results)
    return {
        "task_type": task,
        "target_column": target_col,
        "features_used": feature_cols,
        "excluded_columns": excluded_cols,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "results_df": results_df,
        "best_model_name": best_model_name,
        "best_metrics": results[0],
        "explanation": explanation,
        "class_names": class_names,
        "confusion_matrices": confusion_matrices,
        "saved_model_path": saved_model_path,
    }

