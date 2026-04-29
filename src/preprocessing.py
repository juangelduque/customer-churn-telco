"""Preprocessing and feature engineering for the Telco churn dataset.

All functions are deterministic and side-effect free. The notebook
`02_preprocessing.ipynb` orchestrates the pipeline; this module exposes the
units so they can be reused by `03_modeling.ipynb` and beyond without
re-implementing the same logic.

Design decisions documented in `02_preprocessing.ipynb`:
  - The 6 ``*_No internet service`` dummies are perfectly collinear with
    ``InternetService_No`` (verified empirically) and are dropped.
  - ``TotalCharges`` is dropped from the model feature set because it is
    highly collinear with ``tenure`` (r = 0.83). It is preserved separately
    in the returned ``meta`` DataFrame for downstream business analysis.
  - ``num_services_contracted`` is engineered as a parsimonious anchor metric
    (count of optional services). Kept despite r = 0.80 with MonthlyCharges
    because it has a distinct business interpretation.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Column groupings — single source of truth for which variable is what.
# -----------------------------------------------------------------------------

# Continuous numeric features included in the model matrix (post-engineering).
# TotalCharges is intentionally excluded (collinear with tenure × MonthlyCharges).
NUMERIC_FEATURES: List[str] = [
    "tenure",
    "MonthlyCharges",
    "num_services_contracted",
]

# Binary features stored as Yes/No that map cleanly to 0/1.
BINARY_YESNO_FEATURES: List[str] = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

# Multi-level categorical features that need one-hot encoding.
# Note: SeniorCitizen is included after being converted from 0/1 to Yes/No,
# for consistency with all other binary-like categoricals.
MULTI_CAT_FEATURES: List[str] = [
    "gender",
    "SeniorCitizen",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

TARGET_COLUMN: str = "Churn"

# Columns dropped after one-hot encoding because they are perfectly collinear
# with another feature (verified empirically: corr = 1.000000).
#   - The 6 ``*_No internet service`` dummies are identical to ``InternetService_No``.
#   - ``MultipleLines_No phone service`` is identical to ``1 - PhoneService``.
_REDUNDANT_DUMMIES: List[str] = [
    "OnlineSecurity_No internet service",
    "OnlineBackup_No internet service",
    "DeviceProtection_No internet service",
    "TechSupport_No internet service",
    "StreamingTV_No internet service",
    "StreamingMovies_No internet service",
    "MultipleLines_No phone service",
]


# -----------------------------------------------------------------------------
# Cleaning
# -----------------------------------------------------------------------------


def clean_total_charges(df: pd.DataFrame, fill_value: float = 0.0) -> pd.DataFrame:
    """Convert ``TotalCharges`` from string to float and impute blanks.

    The IBM Telco dataset contains 11 rows where ``TotalCharges`` is a literal
    space character. All 11 correspond to customers with ``tenure = 0`` who
    have not been billed yet, so imputing 0 is semantically correct.
    """
    out = df.copy()
    blank_mask = out["TotalCharges"].astype(str).str.strip() == ""

    if blank_mask.any():
        bad_tenure = out.loc[blank_mask, "tenure"]
        if not (bad_tenure == 0).all():
            raise ValueError(
                "Found blank TotalCharges in rows with tenure > 0. Imputing to 0 "
                "would not be semantically valid in that case. Investigate."
            )

    cleaned = pd.to_numeric(out["TotalCharges"].astype(str).str.strip(), errors="coerce")
    cleaned = cleaned.fillna(fill_value)
    out["TotalCharges"] = cleaned.astype("float64")
    return out


def normalize_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    """Convert ``SeniorCitizen`` (0/1) to a Yes/No string for consistency."""
    out = df.copy()
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return out


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------


_OPTIONAL_SERVICE_COLUMNS: List[str] = [
    "PhoneService",          # Yes / No
    "MultipleLines",         # Yes / No / No phone service
    "OnlineSecurity",        # Yes / No / No internet service
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_num_services_contracted(df: pd.DataFrame) -> pd.DataFrame:
    """Count active optional services per customer.

    A service counts as active iff its value is exactly ``"Yes"``. Range: 0–8.
    """
    out = df.copy()
    out["num_services_contracted"] = sum(
        (out[col] == "Yes").astype(int) for col in _OPTIONAL_SERVICE_COLUMNS
    )
    return out


# -----------------------------------------------------------------------------
# Encoding
# -----------------------------------------------------------------------------


def encode_target(y: pd.Series) -> pd.Series:
    """Map ``Churn`` (Yes/No) to a 0/1 integer Series."""
    if not set(y.dropna().unique()).issubset({"Yes", "No"}):
        raise ValueError(f"Unexpected values in target: {y.unique()}")
    return y.map({"Yes": 1, "No": 0}).astype("int8")


def encode_binaries(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Map Yes/No binary columns to 0/1 integers (returns a copy)."""
    out = df.copy()
    for col in columns:
        unique = set(out[col].dropna().unique())
        if not unique.issubset({"Yes", "No"}):
            raise ValueError(f"Column {col!r} is not pure Yes/No: found {unique}")
        out[col] = out[col].map({"Yes": 1, "No": 0}).astype("int8")
    return out


def one_hot_encode(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = True,
) -> pd.DataFrame:
    """One-hot encode the listed columns. Drops the first level by default
    to avoid the dummy-variable trap when feeding a regularised linear model.
    """
    return pd.get_dummies(df, columns=columns, drop_first=drop_first, dtype="int8")


# -----------------------------------------------------------------------------
# Top-level orchestration
# -----------------------------------------------------------------------------


def build_feature_matrix(
    df_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """End-to-end transformation from raw dataset to (X, y, meta).

    Pipeline applied in order:
      1. clean_total_charges (TotalCharges → float, impute 11 blanks to 0)
      2. normalize_senior_citizen (0/1 → Yes/No)
      3. add_num_services_contracted (engineered count, 0–8)
      4. encode binaries (Partner, Dependents, PhoneService, PaperlessBilling)
      5. one-hot encode multi-level categoricals (drop_first=True)
      6. drop the 7 redundant dummies (perfectly collinear with another
         feature): the 6 ``*_No internet service`` columns (= InternetService_No)
         and ``MultipleLines_No phone service`` (= 1 − PhoneService)
      7. drop ``TotalCharges`` from the feature set (preserved in ``meta``)
      8. drop ``customerID`` (preserved in ``meta``)
      9. split target

    Returns
    -------
    X : pd.DataFrame
        Model feature matrix. All columns numeric (int8 / int64 / float64).
        No NaN. Shape: (7043, 23) on the standard IBM dataset.
    y : pd.Series
        Target, encoded as int8 (1 = churn).
    meta : pd.DataFrame
        Auxiliary information aligned by index with X. Contains ``customerID``
        and ``TotalCharges`` for downstream business analysis (Phase 4) and
        SQL exports (Phase 5).
    """
    df = clean_total_charges(df_raw)
    df = normalize_senior_citizen(df)
    df = add_num_services_contracted(df)
    df = encode_binaries(df, BINARY_YESNO_FEATURES)
    df = one_hot_encode(df, MULTI_CAT_FEATURES, drop_first=True)

    # Drop redundant dummies (verified empirically in the EDA companion notebook).
    df = df.drop(columns=_REDUNDANT_DUMMIES)

    y = encode_target(df[TARGET_COLUMN])
    meta = df[["customerID", "TotalCharges"]].copy()
    X = df.drop(columns=[TARGET_COLUMN, "customerID", "TotalCharges"])

    # Post-conditions.
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Unexpected NaN remaining after preprocessing: {bad}")
    if not all(X.dtypes.apply(lambda d: np.issubdtype(d, np.number))):
        non_numeric = X.dtypes[~X.dtypes.apply(lambda d: np.issubdtype(d, np.number))]
        raise ValueError(f"Non-numeric columns in X: {non_numeric.to_dict()}")
    if len(X) != len(y) or len(X) != len(meta):
        raise ValueError("X, y, and meta must have the same number of rows.")

    return X, y, meta
