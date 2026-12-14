"""Stage 4 – render the static HTML report (docs/index.html) for GitHub Pages.

The page is a single file: data is embedded as JSON and charts are drawn
client-side with Plotly (loaded from its CDN), so it needs no server.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import FEATURES, TARGET, __version__
from ..config import PipelineConfig
from .ingest import load_processed

log = logging.getLogger("walmart_mlp")
TEMPLATES = Path(__file__).parent / "templates"


def store_box_stats(df: pd.DataFrame) -> list[dict]:
    """Precomputed box-plot statistics per store, sorted by median sales."""
    rows = []
    for store, s in df.groupby("Store")[TARGET]:
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        rows.append(
            {
                "store": int(store),
                "q1": q1,
                "median": med,
                "q3": q3,
                "lo": float(s[s >= q1 - 1.5 * iqr].min()),
                "hi": float(s[s <= q3 + 1.5 * iqr].max()),
                "mean": float(s.mean()),
            }
        )
    return sorted(rows, key=lambda r: r["median"])


def build_context(df: pd.DataFrame, eda: dict, results: list[dict]) -> dict:
    focus = df[df["Store"] == eda["focus_store"]]
    by_slug = {r["slug"]: r for r in results}
    for r in results:
        r["ratio"] = r["metrics"]["mae"] / r["baseline"]["mae"]
        r["is_mlp"] = r["config"]["model"] == "mlp"
    boxes = store_box_stats(df)
    payload = {
        "eda": eda,
        "boxes": boxes,
        "focus": {
            "date": focus["Date"].dt.strftime("%Y-%m-%d").tolist(),
            **{c: focus[c].round(3).tolist() for c in [*FEATURES, TARGET]},
        },
        "results": results,
    }
    return {
        "eda": eda,
        "results": results,
        "r": by_slug,
        "median_lo": boxes[0]["median"],
        "median_hi": boxes[-1]["median"],
        "data_json": json.dumps(payload, separators=(",", ":")),
        "version": __version__,
        "generated": date.today().isoformat(),
    }


def render(context: dict) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["usd"] = lambda v: f"${v:,.0f}"
    env.filters["pct"] = lambda v: f"{100 * v:.0f}%"
    return env.get_template("report.html.j2").render(**context)


def run(cfg: PipelineConfig) -> Path:
    for p in (cfg.paths.eda_json, cfg.paths.results_json):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found – run the 'eda' and 'train' stages first.")
    context = build_context(
        load_processed(cfg),
        json.loads(cfg.paths.eda_json.read_text()),
        json.loads(cfg.paths.results_json.read_text()),
    )
    out = cfg.paths.site_dir / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(context))
    (cfg.paths.site_dir / ".nojekyll").touch()
    log.info("   wrote %s (%.0f KB)", out, out.stat().st_size / 1024)
    return out
