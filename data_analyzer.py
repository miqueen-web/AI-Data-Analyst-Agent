"""
data_analyzer.py
Core dataset loading, validation, profiling, statistical analysis,
automated data cleaning, and safe Pandas query helpers for the AI Agent.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

VALID_FILTER_OPERATORS = {
    "==",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "contains",
    "startswith",
    "endswith",
    "isna",
    "notna",
}

VALID_AGG_FUNCTIONS = {
    "mean",
    "sum",
    "count",
    "nunique",
    "median",
    "min",
    "max",
    "std",
}

VALID_CORR_METHODS = {"pearson", "spearman", "kendall"}


class DatasetValidationError(ValueError):
    """Raised when an uploaded file or dataset fails validation checks."""


def _safe_float(val: Any) -> Optional[float]:
    """Convert numpy/pandas scalar to a JSON-safe Python float, or None if NaN/inf."""
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None


def _safe_value(val: Any) -> Any:
    """Convert a pandas scalar value to a JSON-serializable Python type."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return _safe_float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    return str(val) if not isinstance(val, (int, float, str)) else val


def validate_uploaded_file(filename: str, file_size_bytes: int) -> str:
    """Validate uploaded filename extension and size; returns normalized extension."""
    if not filename:
        raise DatasetValidationError("No file name was provided.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file type '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    if file_size_bytes <= 0:
        raise DatasetValidationError("The uploaded file is empty (0 bytes).")
    if file_size_bytes > MAX_FILE_SIZE_BYTES:
        raise DatasetValidationError(
            f"File size ({file_size_bytes / (1024 * 1024):.2f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )
    return ext


def load_dataset(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV or Excel bytes into a validated Pandas DataFrame."""
    ext = validate_uploaded_file(filename, len(file_bytes))
    buffer = io.BytesIO(file_bytes)

    try:
        if ext == ".csv":
            df = None
            last_error: Optional[Exception] = None
            for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    buffer.seek(0)
                    df = pd.read_csv(buffer, encoding=encoding)
                    break
                except UnicodeDecodeError as exc:
                    last_error = exc
            if df is None:
                raise DatasetValidationError(
                    f"Could not decode CSV file with supported encodings: {last_error}"
                )
        elif ext in {".xlsx", ".xls"}:
            buffer.seek(0)
            df = pd.read_excel(buffer)
        else:
            raise DatasetValidationError(f"Unsupported extension: {ext}")
    except DatasetValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The uploaded dataset contains no rows or columns.") from exc
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse dataset '{filename}': {exc}") from exc

    if df is None or df.empty or len(df.columns) == 0:
        raise DatasetValidationError("The uploaded dataset is empty (0 rows or 0 columns).")

    # Clean whitespace from column names and ensure uniqueness
    cleaned_cols: List[str] = []
    seen: Dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        name = str(col).strip() or f"column_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned_cols.append(name)
    df.columns = cleaned_cols

    return df


def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Classify dataset columns into numerical, categorical, datetime, boolean,
    and likely identifier columns.
    """
    numerical_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []
    boolean_cols: List[str] = []
    identifier_cols: List[str] = []

    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            boolean_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numerical_cols.append(col)
        else:
            # Check if object column can cleanly parse as datetime (>85% valid dates)
            if series.dtype == object and series.dropna().shape[0] > 0:
                sample = series.dropna().astype(str).head(100)
                try:
                    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                    if parsed.notna().mean() >= 0.85:
                        datetime_cols.append(col)
                        continue
                except Exception:
                    pass
            categorical_cols.append(col)

        # Heuristic for identifier columns (excluded from ML by default)
        col_lower = col.lower()
        nunique = series.nunique(dropna=True)
        is_id_name = (
            col_lower == "id"
            or col_lower.endswith("_id")
            or col_lower.startswith("id_")
            or "uuid" in col_lower
            or "identifier" in col_lower
        )
        if n_rows > 10 and nunique == n_rows and (is_id_name or col in categorical_cols):
            identifier_cols.append(col)
        elif is_id_name and n_rows > 0 and (nunique / max(n_rows, 1)) > 0.9:
            identifier_cols.append(col)

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
        "identifier": list(dict.fromkeys(identifier_cols)),
    }


def get_dataset_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute a comprehensive structural and data-quality profile of the DataFrame."""
    if df is None or df.empty:
        return {"error": "Dataset is empty."}

    col_types = detect_column_types(df)
    total_cells = int(df.shape[0] * df.shape[1])
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)

    column_details: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing_cnt = int(s.isna().sum())
        missing_pct = round((missing_cnt / len(df)) * 100, 2) if len(df) > 0 else 0.0
        col_role = (
            "Numerical"
            if col in col_types["numerical"]
            else "Datetime"
            if col in col_types["datetime"]
            else "Boolean"
            if col in col_types["boolean"]
            else "Categorical"
        )
        column_details.append(
            {
                "Column": col,
                "Pandas Dtype": str(s.dtype),
                "Detected Type": col_role,
                "Non-Null": int(s.notna().sum()),
                "Missing Count": missing_cnt,
                "Missing %": missing_pct,
                "Unique Values": int(s.nunique(dropna=True)),
                "Sample Value": _safe_value(s.dropna().iloc[0]) if s.dropna().shape[0] > 0 else None,
            }
        )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_cells": total_cells,
        "total_missing": total_missing,
        "missing_pct": round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round((duplicate_rows / len(df)) * 100, 2) if len(df) > 0 else 0.0,
        "memory_mb": memory_mb,
        "column_types": col_types,
        "column_details": column_details,
    }


def get_descriptive_statistics(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return numerical and categorical descriptive statistics tables."""
    col_types = detect_column_types(df)
    num_cols = col_types["numerical"]
    cat_cols = col_types["categorical"] + col_types["boolean"]

    if num_cols:
        num_stats = df[num_cols].describe().T
        num_stats["median"] = df[num_cols].median(numeric_only=True)
        num_stats["skewness"] = df[num_cols].skew(numeric_only=True)
        num_stats["missing"] = df[num_cols].isna().sum()
        num_stats = num_stats[
            ["count", "missing", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "skewness"]
        ].round(4)
    else:
        num_stats = pd.DataFrame()

    cat_rows: List[Dict[str, Any]] = []
    for col in cat_cols:
        s = df[col].dropna()
        mode_vals = s.mode()
        top_val = _safe_value(mode_vals.iloc[0]) if len(mode_vals) > 0 else None
        top_freq = int((s == mode_vals.iloc[0]).sum()) if len(mode_vals) > 0 else 0
        cat_rows.append(
            {
                "Column": col,
                "Count": int(s.shape[0]),
                "Missing": int(df[col].isna().sum()),
                "Unique": int(s.nunique()),
                "Top Value": top_val,
                "Top Freq": top_freq,
                "Top %": round((top_freq / len(s)) * 100, 2) if len(s) > 0 else 0.0,
            }
        )
    cat_stats = pd.DataFrame(cat_rows)
    return num_stats, cat_stats


# ---------------------------------------------------------------------------
# Outlier Detection & Automated Data Cleaning
# ---------------------------------------------------------------------------


def detect_outliers_iqr(
    df: pd.DataFrame, columns: Optional[List[str]] = None, multiplier: float = 1.5
) -> Dict[str, Any]:
    """Detect outliers in numerical columns using the Interquartile Range (IQR) rule."""
    num_cols = detect_column_types(df)["numerical"]
    target_cols = [c for c in (columns or num_cols) if c in num_cols]
    if not target_cols:
        return {"columns": {}, "total_outlier_rows": 0, "method": "IQR", "multiplier": multiplier}

    outlier_mask = pd.Series(False, index=df.index)
    col_results: Dict[str, Dict[str, Any]] = {}

    for col in target_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        col_mask = (df[col] < lower) | (df[col] > upper)
        count = int(col_mask.sum())
        outlier_mask = outlier_mask | col_mask.fillna(False)
        sample_outliers = [_safe_value(v) for v in df.loc[col_mask, col].head(5).tolist()]
        col_results[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": count,
            "outlier_pct": round((count / len(df)) * 100, 2) if len(df) > 0 else 0.0,
            "sample_outliers": sample_outliers,
        }

    return {
        "method": "IQR",
        "multiplier": multiplier,
        "total_outlier_rows": int(outlier_mask.sum()),
        "columns": col_results,
    }


def clean_dataset(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    numeric_missing_strategy: str = "median",
    categorical_missing_strategy: str = "mode",
    constant_numeric_fill: float = 0.0,
    constant_categorical_fill: str = "Unknown",
    drop_high_missing_cols_pct: Optional[float] = None,
    outlier_action: str = "none",
    iqr_multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Create a cleaned copy of the dataset without mutating the original DataFrame.

    Returns (cleaned_df, cleaning_report).
    """
    if df is None or df.empty:
        raise DatasetValidationError("Cannot clean an empty dataset.")

    before_profile = get_dataset_profile(df)
    before_outliers = detect_outliers_iqr(df, multiplier=iqr_multiplier)

    cleaned = df.copy()
    actions_log: List[str] = []

    # 1. Optional: Drop columns exceeding missing percentage threshold
    dropped_cols: List[str] = []
    if drop_high_missing_cols_pct is not None and 0 < drop_high_missing_cols_pct < 100:
        missing_pct_series = cleaned.isna().mean() * 100
        dropped_cols = missing_pct_series[missing_pct_series >= drop_high_missing_cols_pct].index.tolist()
        if dropped_cols and len(dropped_cols) < len(cleaned.columns):
            cleaned = cleaned.drop(columns=dropped_cols)
            actions_log.append(
                f"Dropped {len(dropped_cols)} column(s) with >= {drop_high_missing_cols_pct}% missing values: {', '.join(dropped_cols)}"
            )

    # 2. Remove duplicate rows
    duplicates_removed = 0
    if remove_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            duplicates_removed = dup_count
            actions_log.append(f"Removed {dup_count} duplicate row(s).")

    # 3. Handle missing values
    col_types = detect_column_types(cleaned)
    num_cols = col_types["numerical"]
    cat_cols = [c for c in cleaned.columns if c not in num_cols]

    rows_before_dropna = len(cleaned)
    if numeric_missing_strategy == "drop_rows" and num_cols:
        cleaned = cleaned.dropna(subset=num_cols).reset_index(drop=True)
    if categorical_missing_strategy == "drop_rows" and cat_cols:
        cleaned = cleaned.dropna(subset=cat_cols).reset_index(drop=True)
    rows_dropped_na = rows_before_dropna - len(cleaned)
    if rows_dropped_na > 0:
        actions_log.append(f"Dropped {rows_dropped_na} row(s) containing missing values.")

    filled_cols = 0
    for col in num_cols:
        if cleaned[col].isna().sum() == 0:
            continue
        if numeric_missing_strategy == "mean":
            cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
            filled_cols += 1
        elif numeric_missing_strategy == "median":
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            filled_cols += 1
        elif numeric_missing_strategy == "mode":
            mode_val = cleaned[col].mode()
            if not mode_val.empty:
                cleaned[col] = cleaned[col].fillna(mode_val.iloc[0])
                filled_cols += 1
        elif numeric_missing_strategy == "constant":
            cleaned[col] = cleaned[col].fillna(constant_numeric_fill)
            filled_cols += 1
        elif numeric_missing_strategy == "ffill":
            cleaned[col] = cleaned[col].ffill().bfill()
            filled_cols += 1
        elif numeric_missing_strategy == "bfill":
            cleaned[col] = cleaned[col].bfill().ffill()
            filled_cols += 1

    for col in cat_cols:
        if cleaned[col].isna().sum() == 0:
            continue
        if categorical_missing_strategy == "mode":
            mode_val = cleaned[col].mode()
            fill_val = mode_val.iloc[0] if not mode_val.empty else constant_categorical_fill
            cleaned[col] = cleaned[col].fillna(fill_val)
            filled_cols += 1
        elif categorical_missing_strategy == "constant":
            cleaned[col] = cleaned[col].fillna(constant_categorical_fill)
            filled_cols += 1
        elif categorical_missing_strategy == "ffill":
            cleaned[col] = cleaned[col].ffill().bfill()
            filled_cols += 1
        elif categorical_missing_strategy == "bfill":
            cleaned[col] = cleaned[col].bfill().ffill()
            filled_cols += 1

    if filled_cols > 0:
        actions_log.append(
            f"Imputed missing values across {filled_cols} column(s) "
            f"(numeric='{numeric_missing_strategy}', categorical='{categorical_missing_strategy}')."
        )

    # 4. Handle outliers if requested
    outliers_handled = 0
    if outlier_action in {"cap", "remove"} and num_cols:
        if outlier_action == "cap":
            for col in num_cols:
                s = cleaned[col].dropna()
                if s.empty:
                    continue
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = q3 - q1
                lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
                mask = (cleaned[col] < lower) | (cleaned[col] > upper)
                cnt = int(mask.sum())
                if cnt > 0:
                    cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                    outliers_handled += cnt
            if outliers_handled > 0:
                actions_log.append(
                    f"Capped (Winsorized) {outliers_handled} outlier value(s) to IQR ({iqr_multiplier}x) bounds."
                )
        elif outlier_action == "remove":
            keep_mask = pd.Series(True, index=cleaned.index)
            for col in num_cols:
                s = cleaned[col].dropna()
                if s.empty:
                    continue
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = q3 - q1
                lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
                keep_mask = keep_mask & (cleaned[col].isna() | ((cleaned[col] >= lower) & (cleaned[col] <= upper)))
            removed_cnt = int((~keep_mask).sum())
            if removed_cnt > 0 and keep_mask.sum() > 0:
                cleaned = cleaned.loc[keep_mask].reset_index(drop=True)
                outliers_handled = removed_cnt
                actions_log.append(
                    f"Removed {removed_cnt} row(s) containing IQR ({iqr_multiplier}x) outliers."
                )

    after_profile = get_dataset_profile(cleaned)
    after_outliers = detect_outliers_iqr(cleaned, multiplier=iqr_multiplier)

    report = {
        "actions": actions_log or ["No modifications were necessary for the selected options."],
        "dropped_columns": dropped_cols,
        "duplicates_removed": duplicates_removed,
        "outliers_handled": outliers_handled,
        "before": {
            "rows": before_profile["rows"],
            "columns": before_profile["columns"],
            "missing_cells": before_profile["total_missing"],
            "duplicate_rows": before_profile["duplicate_rows"],
            "outlier_rows": before_outliers["total_outlier_rows"],
        },
        "after": {
            "rows": after_profile["rows"],
            "columns": after_profile["columns"],
            "missing_cells": after_profile["total_missing"],
            "duplicate_rows": after_profile["duplicate_rows"],
            "outlier_rows": after_outliers["total_outlier_rows"],
        },
    }
    return cleaned, report


# ---------------------------------------------------------------------------
# AI Agent Tool Implementations (Validated, Safe, Deterministic Pandas)
# ---------------------------------------------------------------------------


def tool_get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return high-level dataset summary: dimensions, column types, missingness, duplicates, and top stats."""
    profile = get_dataset_profile(df)
    num_stats, cat_stats = get_descriptive_statistics(df)
    return {
        "rows": profile["rows"],
        "columns": profile["columns"],
        "column_names": list(df.columns),
        "column_types": profile["column_types"],
        "total_missing_cells": profile["total_missing"],
        "missing_percentage": profile["missing_pct"],
        "duplicate_rows": profile["duplicate_rows"],
        "memory_mb": profile["memory_mb"],
        "numerical_summary": num_stats.reset_index().rename(columns={"index": "column"}).to_dict(orient="records")
        if not num_stats.empty
        else [],
        "categorical_summary": cat_stats.to_dict(orient="records") if not cat_stats.empty else [],
    }


def tool_get_column_information(
    df: pd.DataFrame, column_name: Optional[str] = None
) -> Dict[str, Any]:
    """Return detailed schema and value distributions for one column or all columns."""
    profile = get_dataset_profile(df)
    if column_name is None or column_name == "":
        return {"columns": profile["column_details"]}

    if column_name not in df.columns:
        return {
            "error": f"Column '{column_name}' does not exist.",
            "available_columns": list(df.columns),
        }

    s = df[column_name]
    info: Dict[str, Any] = {
        "column": column_name,
        "dtype": str(s.dtype),
        "non_null_count": int(s.notna().sum()),
        "missing_count": int(s.isna().sum()),
        "missing_pct": round((int(s.isna().sum()) / len(df)) * 100, 2) if len(df) > 0 else 0.0,
        "unique_count": int(s.nunique(dropna=True)),
        "top_values": [
            {"value": _safe_value(k), "count": int(v)}
            for k, v in s.value_counts(dropna=True).head(10).items()
        ],
    }
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        info.update(
            {
                "min": _safe_float(s.min()),
                "max": _safe_float(s.max()),
                "mean": _safe_float(s.mean()),
                "median": _safe_float(s.median()),
                "std": _safe_float(s.std()),
            }
        )
    return info


def tool_calculate_statistics(
    df: pd.DataFrame, column_name: str, metrics: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Calculate exact descriptive statistics for a specified column."""
    if column_name not in df.columns:
        return {
            "error": f"Column '{column_name}' not found.",
            "available_columns": list(df.columns),
        }

    s = df[column_name].dropna()
    if s.empty:
        return {"error": f"Column '{column_name}' contains only missing values."}

    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        vc = s.value_counts().head(10)
        return {
            "column": column_name,
            "type": "categorical",
            "count": int(s.shape[0]),
            "unique_count": int(s.nunique()),
            "mode": _safe_value(s.mode().iloc[0]) if not s.mode().empty else None,
            "top_value_counts": [{"value": _safe_value(k), "count": int(v)} for k, v in vc.items()],
        }

    all_metrics = {
        "count": int(s.shape[0]),
        "sum": _safe_float(s.sum()),
        "mean": _safe_float(s.mean()),
        "median": _safe_float(s.median()),
        "std": _safe_float(s.std()),
        "variance": _safe_float(s.var()),
        "min": _safe_float(s.min()),
        "q25": _safe_float(s.quantile(0.25)),
        "q75": _safe_float(s.quantile(0.75)),
        "max": _safe_float(s.max()),
        "iqr": _safe_float(s.quantile(0.75) - s.quantile(0.25)),
        "skewness": _safe_float(s.skew()),
        "kurtosis": _safe_float(s.kurtosis()),
    }
    if metrics:
        filtered = {m: all_metrics[m] for m in metrics if m in all_metrics}
        if filtered:
            return {"column": column_name, "type": "numerical", "statistics": filtered}
    return {"column": column_name, "type": "numerical", "statistics": all_metrics}


def tool_filter_dataset(
    df: pd.DataFrame,
    column_name: str,
    operator: str,
    value: Optional[Any] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    """Filter the DataFrame safely using validated column names and comparison operators."""
    if column_name not in df.columns:
        return {"error": f"Column '{column_name}' not found.", "available_columns": list(df.columns)}
    if operator not in VALID_FILTER_OPERATORS:
        return {
            "error": f"Invalid operator '{operator}'. Allowed: {sorted(VALID_FILTER_OPERATORS)}"
        }

    limit = max(1, min(int(limit), 50))
    s = df[column_name]

    try:
        if operator == "isna":
            mask = s.isna()
        elif operator == "notna":
            mask = s.notna()
        elif operator in {"contains", "startswith", "endswith"}:
            if value is None:
                return {"error": f"Operator '{operator}' requires a non-null 'value'."}
            str_s = s.astype(str)
            val_str = str(value)
            if operator == "contains":
                mask = str_s.str.contains(val_str, case=False, na=False, regex=False)
            elif operator == "startswith":
                mask = str_s.str.lower().str.startswith(val_str.lower(), na=False)
            else:
                mask = str_s.str.lower().str.endswith(val_str.lower(), na=False)
        else:
            if value is None:
                return {"error": f"Operator '{operator}' requires a 'value'."}
            cmp_val = value
            if pd.api.types.is_numeric_dtype(s) and not isinstance(value, (int, float)):
                cmp_val = float(value)
            if operator == "==":
                mask = s == cmp_val
            elif operator == "!=":
                mask = s != cmp_val
            elif operator == ">":
                mask = s > cmp_val
            elif operator == ">=":
                mask = s >= cmp_val
            elif operator == "<":
                mask = s < cmp_val
            else:
                mask = s <= cmp_val
    except Exception as exc:
        return {"error": f"Failed to filter '{column_name}' with '{operator}' and '{value}': {exc}"}

    filtered = df.loc[mask]
    preview = filtered.head(limit).map(_safe_value).to_dict(orient="records")
    return {
        "column": column_name,
        "operator": operator,
        "value": value,
        "matching_rows": int(filtered.shape[0]),
        "total_rows": int(df.shape[0]),
        "match_percentage": round((filtered.shape[0] / len(df)) * 100, 2) if len(df) > 0 else 0.0,
        "preview_rows": preview,
    }


def tool_group_and_aggregate(
    df: pd.DataFrame,
    group_by: str,
    agg_column: str,
    agg_func: str = "mean",
    sort_desc: bool = True,
    limit: int = 15,
) -> Dict[str, Any]:
    """Group by a column and aggregate another column using validated Pandas operations."""
    if group_by not in df.columns:
        return {"error": f"Group column '{group_by}' not found.", "available_columns": list(df.columns)}
    if agg_column not in df.columns:
        return {"error": f"Aggregation column '{agg_column}' not found.", "available_columns": list(df.columns)}
    if agg_func not in VALID_AGG_FUNCTIONS:
        return {"error": f"Invalid agg_func '{agg_func}'. Allowed: {sorted(VALID_AGG_FUNCTIONS)}"}

    numeric_only_funcs = {"mean", "sum", "median", "std"}
    if agg_func in numeric_only_funcs and (
        not pd.api.types.is_numeric_dtype(df[agg_column]) or pd.api.types.is_bool_dtype(df[agg_column])
    ):
        return {
            "error": f"Aggregation '{agg_func}' requires a numerical column, but '{agg_column}' is {df[agg_column].dtype}."
        }

    limit = max(1, min(int(limit), 50))
    grouped = df.groupby(group_by, dropna=False)[agg_column].agg(agg_func)
    grouped = grouped.sort_values(ascending=not sort_desc)
    total_groups = int(len(grouped))
    top_grouped = grouped.head(limit)

    records = [
        {group_by: _safe_value(idx), f"{agg_func}_{agg_column}": _safe_value(val)}
        for idx, val in top_grouped.items()
    ]
    return {
        "group_by": group_by,
        "agg_column": agg_column,
        "agg_func": agg_func,
        "total_groups": total_groups,
        "results": records,
    }


def tool_calculate_correlation(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate correlation matrix and strongest positive/negative correlation pairs."""
    if method not in VALID_CORR_METHODS:
        return {"error": f"Invalid correlation method '{method}'. Allowed: {sorted(VALID_CORR_METHODS)}"}

    num_cols = detect_column_types(df)["numerical"]
    if columns:
        selected = [c for c in columns if c in num_cols]
    else:
        selected = num_cols

    if len(selected) < 2:
        return {
            "error": "At least two numerical columns are required to compute correlations.",
            "numerical_columns": num_cols,
        }

    corr_df = df[selected].corr(method=method).round(4)

    if target_column and target_column in corr_df.columns:
        target_series = corr_df[target_column].drop(labels=[target_column]).sort_values(
            key=lambda x: x.abs(), ascending=False
        )
        return {
            "method": method,
            "target_column": target_column,
            "correlations_with_target": [
                {"column": col, "correlation": _safe_float(val)}
                for col, val in target_series.items()
            ],
        }

    # Find top correlated pairs
    pairs: List[Dict[str, Any]] = []
    cols_list = list(corr_df.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            val = corr_df.iloc[i, j]
            if pd.notna(val):
                pairs.append(
                    {
                        "column_1": cols_list[i],
                        "column_2": cols_list[j],
                        "correlation": _safe_float(val),
                        "abs_correlation": abs(float(val)),
                    }
                )
    pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
    for p in pairs:
        p.pop("abs_correlation", None)

    matrix_dict = {
        col: {row: _safe_float(corr_df.loc[row, col]) for row in corr_df.index}
        for col in corr_df.columns
    }
    return {
        "method": method,
        "columns": cols_list,
        "top_correlated_pairs": pairs[:10],
        "correlation_matrix": matrix_dict,
    }


def tool_detect_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Identify columns with missing values, exact counts, and percentages."""
    missing_counts = df.isna().sum()
    missing_cols = missing_counts[missing_counts > 0].sort_values(ascending=False)
    details = [
        {
            "column": col,
            "missing_count": int(cnt),
            "missing_percentage": round((int(cnt) / len(df)) * 100, 2) if len(df) > 0 else 0.0,
            "dtype": str(df[col].dtype),
        }
        for col, cnt in missing_cols.items()
    ]
    return {
        "total_rows": int(len(df)),
        "total_missing_cells": int(missing_counts.sum()),
        "columns_with_missing_count": len(details),
        "columns_with_missing": details,
    }


def tool_identify_outliers(
    df: pd.DataFrame,
    column_name: Optional[str] = None,
    method: str = "iqr",
    threshold: float = 1.5,
) -> Dict[str, Any]:
    """Identify outliers in one or all numerical columns using IQR or Z-score."""
    num_cols = detect_column_types(df)["numerical"]
    if column_name:
        if column_name not in df.columns:
            return {"error": f"Column '{column_name}' not found."}
        if column_name not in num_cols:
            return {"error": f"Column '{column_name}' is not numerical."}
        target_cols = [column_name]
    else:
        target_cols = num_cols

    if not target_cols:
        return {"error": "No numerical columns available for outlier detection."}

    method_lower = method.lower()
    if method_lower == "zscore":
        z_thresh = threshold if threshold > 0 else 3.0
        results: Dict[str, Any] = {}
        for col in target_cols:
            s = df[col].dropna()
            if s.empty or s.std() == 0:
                continue
            z = ((df[col] - s.mean()) / s.std()).abs()
            mask = z > z_thresh
            results[col] = {
                "outlier_count": int(mask.sum()),
                "outlier_pct": round((int(mask.sum()) / len(df)) * 100, 2),
                "sample_outliers": [_safe_value(v) for v in df.loc[mask, col].head(5).tolist()],
            }
        return {"method": "zscore", "threshold": z_thresh, "columns": results}

    return detect_outliers_iqr(df, columns=target_cols, multiplier=threshold if threshold > 0 else 1.5)
    
