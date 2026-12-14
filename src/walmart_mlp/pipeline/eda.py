"""Stage 2 – exploratory analysis: summary statistics and figures."""

from __future__ import annotations

import json
import logging

import pandas as pd

from .. import FEATURES, TARGET, plots
from ..config import PipelineConfig
from .ingest import load_processed

log = logging.getLogger("walmart_mlp")
FOCUS_STORE = 36


def summarize(df: pd.DataFrame, focus_store: int = FOCUS_STORE) -> dict:
    cols = [*FEATURES, TARGET]
    per_store_var = df.groupby("Store")[TARGET].var()
    focus = df[df["Store"] == focus_store]
    per_store_corr = (
        df.groupby("Store")[cols]
        .apply(lambda g: g.corr()[TARGET].drop(TARGET))
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    return {
        "n_rows": len(df),
        "n_stores": int(df["Store"].nunique()),
        "date_min": str(df["Date"].min().date()),
        "date_max": str(df["Date"].max().date()),
        "sales_mean": float(df[TARGET].mean()),
        "sales_min": float(df[TARGET].min()),
        "sales_max": float(df[TARGET].max()),
        # share of total sales variance explained by *which store* it is
        "between_store_variance_share": float(1 - per_store_var.mean() / df[TARGET].var()),
        "corr_all_stores": df[cols].corr()[TARGET].drop(TARGET).round(4).to_dict(),
        "focus_store": focus_store,
        "focus_store_rows": len(focus),
        "corr_focus_store": focus[cols].corr()[TARGET].drop(TARGET).round(4).to_dict(),
        "corr_per_store": per_store_corr,
    }


def run(cfg: PipelineConfig) -> dict:
    df = load_processed(cfg)
    summary = summarize(df)
    cfg.paths.eda_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.eda_json.write_text(json.dumps(summary, indent=2))

    out = cfg.paths.figures_dir / "eda"
    plots.sales_by_store(df, out / "sales_by_store.png", highlight=FOCUS_STORE)
    plots.feature_distributions(df, out / "feature_distributions.png")
    plots.focus_store_scatter(df, out / f"store{FOCUS_STORE}_features.png", store=FOCUS_STORE)
    log.info(
        "   store identity explains %.0f%% of sales variance; store %d CPI corr = %.2f",
        100 * summary["between_store_variance_share"],
        FOCUS_STORE,
        summary["corr_focus_store"]["CPI"],
    )
    return summary
