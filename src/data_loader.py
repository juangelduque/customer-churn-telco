"""Data loading utilities for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

# Canonical location of the raw dataset within the repo.
DEFAULT_RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco_churn.csv"

# Public mirror of the IBM Telco Customer Churn dataset. Used as a fallback
# when the file is not present locally.
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

EXPECTED_SHAPE = (7043, 21)
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def download_dataset(destination: Path = DEFAULT_RAW_PATH) -> Path:
    """Download the raw dataset from the public IBM mirror.

    Parameters
    ----------
    destination : Path
        Where to save the CSV file. Parent directories are created if missing.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {DATASET_URL}")
    urllib.request.urlretrieve(DATASET_URL, destination)
    print(f"Saved to {destination}")
    return destination


def load_raw(path: Path = DEFAULT_RAW_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw Telco churn dataset, downloading it if missing.

    Parameters
    ----------
    path : Path
        Location of the raw CSV file.
    download_if_missing : bool
        If True (default), the file is downloaded from the public mirror when
        it is not present at ``path``.

    Returns
    -------
    pd.DataFrame
        Raw dataset as loaded from disk (no transformations applied).
    """
    path = Path(path)
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Dataset not found at {path}")
        download_dataset(path)
    return pd.read_csv(path)


def validate_raw(df: pd.DataFrame) -> dict:
    """Run integrity checks against the expected schema.

    Returns a dictionary with the result of each check. Raises ``AssertionError``
    only on shape and column-set mismatches; softer checks are reported as
    booleans for the caller to inspect.
    """
    assert df.shape == EXPECTED_SHAPE, (
        f"Unexpected shape {df.shape}, expected {EXPECTED_SHAPE}"
    )
    assert list(df.columns) == EXPECTED_COLUMNS, (
        "Column names or order differ from the expected schema."
    )

    return {
        "shape_ok": True,
        "columns_ok": True,
        "n_unique_customers": df["customerID"].nunique(),
        "churn_rate": float((df["Churn"] == "Yes").mean()),
        "total_charges_blank_count": int((df["TotalCharges"].astype(str).str.strip() == "").sum()),
    }
