"""Dataset loading.

The data is the public Kaggle dataset ``yasserh/walmart-dataset`` (45 stores,
weekly observations from Feb 2010 to Oct 2012). It is downloaded at runtime with
``kagglehub`` and cached under ``data/raw`` so it is never committed to the repo.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from . import FEATURES, TARGET

KAGGLE_HANDLE = "yasserh/walmart-dataset"
CSV_NAME = "Walmart.csv"
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / CSV_NAME

EXPECTED_COLUMNS = [
    "Store",
    "Date",
    TARGET,
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]


def download(dest: Path = DEFAULT_CACHE) -> Path:
    """Download the CSV from Kaggle (if not cached) and return its local path."""
    if dest.exists():
        return dest
    import kagglehub  # imported lazily so tests don't need network access

    src_dir = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_dir / CSV_NAME, dest)
    return dest


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, parse dates and coerce numeric features."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    for col in [*FEATURES, TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    # The original notebook filled NaNs with 0; the dataset has none, but keep the
    # behaviour explicit and safe by dropping incomplete rows instead.
    df = df.dropna(subset=[*FEATURES, TARGET])
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def load(path: Path | str | None = None) -> pd.DataFrame:
    """Load and clean the Walmart dataset, downloading it if needed."""
    csv_path = Path(path) if path else download()
    return clean(pd.read_csv(csv_path))
