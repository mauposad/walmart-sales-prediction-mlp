"""Stage 3 – train every configured experiment, evaluate, save artifacts."""

from __future__ import annotations

import dataclasses
import json
import logging

import joblib

from .. import plots
from ..config import PipelineConfig
from ..model import ExperimentResult, run_experiment
from .ingest import load_processed

log = logging.getLogger("walmart_mlp")


def run(
    cfg: PipelineConfig,
    groups: list[str] | None = None,
    max_epochs: int | None = None,
) -> list[ExperimentResult]:
    """Run experiments. ``max_epochs`` caps training length for quick smoke runs."""
    df = load_processed(cfg)
    experiments = [e for e in cfg.experiments if not groups or e.group in groups]
    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)

    results: list[ExperimentResult] = []
    for exp in experiments:
        if max_epochs:
            exp = dataclasses.replace(exp, epochs=min(exp.epochs, max_epochs))
        result, model, x_scaler, y_scaler = run_experiment(df, exp)
        m, b = result.metrics, result.baseline
        log.info(
            f"   {exp.name:<38} MAE ${m['mae']:>11,.0f}  R² {m['r2']:7.3f}"
            f"   (baseline MAE ${b['mae']:,.0f})"
        )
        results.append(result)

        stem = cfg.paths.models_dir / exp.slug
        if exp.model == "mlp":
            model.save(stem.with_suffix(".keras"))
        else:
            joblib.dump(model, stem.with_suffix(".joblib"))
        joblib.dump(
            {"x_scaler": x_scaler, "y_scaler": y_scaler, "config": dataclasses.asdict(exp)},
            stem.with_name(f"{exp.slug}_scalers.joblib"),
        )

    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.results_json.write_text(json.dumps([r.to_dict() for r in results], indent=2))

    figs = cfg.paths.figures_dir
    for group in sorted({r.config.group for r in results}):
        subset = [r for r in results if r.config.group == group]
        plots.loss_curves(subset, figs / group / "loss_curves.png")
        plots.predicted_vs_actual(subset, figs / group / "predicted_vs_actual.png")
    plots.error_vs_baseline(results, figs / "error_vs_baseline.png")
    return results
