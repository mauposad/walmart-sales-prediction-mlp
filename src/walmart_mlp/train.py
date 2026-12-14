"""Run all experiments and write metrics, figures and the best model.

Usage::

    walmart-mlp                 # or: python -m walmart_mlp.train
    walmart-mlp --epochs 20     # quicker smoke run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

import joblib

from . import data, plots
from .config import load_config
from .model import run_experiment

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("walmart_mlp")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, help="Path to Walmart.csv (default: download)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    df = data.load(args.data)
    log.info("Loaded %d rows across %d stores", len(df), df["Store"].nunique())

    fig_dir = args.reports_dir / "figures"
    plots.sales_by_store(df, fig_dir / "sales_by_store.png")
    plots.feature_distributions(df, fig_dir / "feature_distributions.png")

    results, best = [], None
    notebook_runs = [e for e in load_config().experiments if e.group == "notebook"]
    for cfg in notebook_runs:
        cfg = dataclasses.replace(cfg, epochs=args.epochs)
        log.info("Training %s ...", cfg.name)
        result, model, x_scaler, y_scaler = run_experiment(df, cfg)
        m, b = result.metrics, result.baseline
        log.info(
            f"  RMSE ${m['rmse']:>12,.0f} | MAE ${m['mae']:>12,.0f} | R² {m['r2']:6.3f}"
            f"   (mean-baseline MAE ${b['mae']:,.0f})"
        )
        results.append(result)
        if best is None or m["r2"] > best[0].metrics["r2"]:
            best = (result, model, x_scaler, y_scaler)

    plots.loss_curves(results, fig_dir / "loss_curves.png")
    plots.predicted_vs_actual(results, fig_dir / "predicted_vs_actual.png")
    plots.error_vs_baseline(results, fig_dir / "error_vs_baseline.png")

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.reports_dir / "results.json"
    metrics_path.write_text(json.dumps([r.to_dict() for r in results], indent=2))
    log.info("Wrote %s and figures to %s", metrics_path, fig_dir)

    result, model, x_scaler, y_scaler = best
    args.models_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.models_dir / f"mlp_{result.config.slug}.keras")
    joblib.dump(
        {"x_scaler": x_scaler, "y_scaler": y_scaler, "config": dataclasses.asdict(result.config)},
        args.models_dir / f"scalers_{result.config.slug}.joblib",
    )
    log.info("Saved best model (%s) to %s", result.config.name, args.models_dir)


if __name__ == "__main__":
    main()
