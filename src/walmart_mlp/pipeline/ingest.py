"""Stage 1 – download the raw Kaggle CSV, validate and clean it."""

from __future__ import annotations

import logging

import pandas as pd

from .. import data
from ..config import PipelineConfig

log = logging.getLogger("walmart_mlp")


def run(cfg: PipelineConfig) -> pd.DataFrame:
    raw_path = data.download(cfg.paths.raw_csv)
    df = data.clean(pd.read_csv(raw_path))
    cfg.paths.processed_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.paths.processed_csv, index=False)
    log.info(
        "   %d rows · %d stores · %s → %s",
        len(df),
        df["Store"].nunique(),
        df["Date"].min().date(),
        df["Date"].max().date(),
    )
    return df


def load_processed(cfg: PipelineConfig) -> pd.DataFrame:
    """Read the ingest stage's output (used by later stages)."""
    path = cfg.paths.processed_csv
    if not path.exists():
        raise FileNotFoundError(f"{path} not found – run the 'ingest' stage first.")
    return pd.read_csv(path, parse_dates=["Date"])
