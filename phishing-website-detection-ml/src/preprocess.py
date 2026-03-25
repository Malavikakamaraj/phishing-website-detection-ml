from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

LABEL_CANDIDATES = ["class", "Class", "label", "Label", "result", "Result", "status", "Status"]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def detect_label_column(df: pd.DataFrame) -> str:
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not find a label column. Expected one of: "
        + ", ".join(LABEL_CANDIDATES)
    )


def normalize_labels(y: pd.Series) -> pd.Series:
    mapped = y.copy()

    # Common text labels
    text_map = {
        "phishing": 1,
        "legitimate": 0,
        "legit": 0,
        "safe": 0,
        "malicious": 1,
        "benign": 0,
    }
    if mapped.dtype == object:
        mapped = mapped.astype(str).str.strip().str.lower().map(lambda v: text_map.get(v, v))

    # Common numeric conventions: -1/1 -> 0/1
    mapped = pd.to_numeric(mapped, errors="coerce")
    if mapped.isna().any():
        raise ValueError("Label column contains unsupported non-numeric values after normalization.")

    unique_vals = set(mapped.unique().tolist())
    if unique_vals == {-1, 1}:
        mapped = mapped.replace({-1: 0, 1: 1})

    unique_vals = set(mapped.unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Normalized labels must be binary 0/1, found: {sorted(unique_vals)}")

    return mapped.astype(int)


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X = X.dropna(axis=0)

    # Convert object columns to numeric when possible
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    # Fill any remaining missing values with median
    X = X.fillna(X.median(numeric_only=True))

    # Keep only numeric columns
    non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        X = X.drop(columns=non_numeric)

    if X.empty:
        raise ValueError("No numeric feature columns available after preprocessing.")

    return X


def prepare_data(csv_path: str | Path) -> Tuple[pd.DataFrame, pd.Series]:
    df = load_dataset(csv_path)
    label_col = detect_label_column(df)
    y = normalize_labels(df[label_col])
    X = clean_features(df.drop(columns=[label_col]))

    # Align after dropping NA rows in features if needed
    common_index = X.index.intersection(y.index)
    X = X.loc[common_index].reset_index(drop=True)
    y = y.loc[common_index].reset_index(drop=True)
    return X, y
