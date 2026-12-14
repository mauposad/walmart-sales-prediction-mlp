"""Static matplotlib figures used by the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from . import FEATURES, TARGET
from .model import ExperimentResult

sns.set_theme(style="whitegrid", context="notebook")
MILLIONS = FuncFormatter(lambda x, _: f"${x / 1e6:.1f}M")
THOUSANDS = FuncFormatter(lambda x, _: f"${x / 1e3:,.0f}K")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def sales_by_store(df: pd.DataFrame, out: Path, highlight: int = 36) -> Path:
    order = df.groupby("Store")[TARGET].median().sort_values().index
    palette = {s: ("#d62728" if s == highlight else "#9ecae1") for s in order}
    fig, ax = plt.subplots(figsize=(14, 4.5))
    sns.boxplot(
        data=df,
        x="Store",
        y=TARGET,
        order=order,
        hue="Store",
        palette=palette,
        legend=False,
        fliersize=1.5,
        ax=ax,
    )
    ax.yaxis.set_major_formatter(MILLIONS)
    ax.set_title(f"Weekly sales by store (sorted by median; Store {highlight} in red)")
    ax.set_xlabel("Store")
    ax.set_ylabel("Weekly sales")
    return _save(fig, out)


def feature_distributions(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(15, 3.8))
    for ax, col in zip(axes, FEATURES, strict=True):
        sns.histplot(df[col], kde=True, ax=ax, color="#3182bd")
        ax.set_title(col.replace("_", " "))
        ax.set_xlabel("")
    fig.suptitle("Distribution of macroeconomic predictors", y=1.03)
    return _save(fig, out)


def loss_curves(results: list[ExperimentResult], out: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, r in zip(axes.flat, results, strict=True):
        ax.plot(r.history["loss"], label="Train")
        ax.plot(r.history["val_loss"], label="Validation")
        ax.set_title(r.config.name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE ($²)" if not r.config.standardize_target else "MSE (std. units²)")
        ax.legend()
    fig.suptitle("Training vs. validation loss", fontsize=14)
    fig.tight_layout()
    return _save(fig, out)


def predicted_vs_actual(results: list[ExperimentResult], out: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, r in zip(axes.flat, results, strict=True):
        lo, hi = min(r.y_test.min(), r.y_pred.min()), max(r.y_test.max(), r.y_pred.max())
        ax.scatter(r.y_test, r.y_pred, alpha=0.35, s=12)
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="Perfect prediction")
        fmt = THOUSANDS if r.config.store else MILLIONS
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_title(f"{r.config.name}  (R² = {r.metrics['r2']:.2f})")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend(loc="upper left")
    fig.suptitle("Predicted vs. actual weekly sales (held-out 40%)", fontsize=14)
    fig.tight_layout()
    return _save(fig, out)


def error_vs_baseline(results: list[ExperimentResult], out: Path) -> Path:
    """MLP MAE as a ratio of the mean-baseline MAE (< 1 means the MLP adds value)."""
    names = [r.config.name for r in results]
    ratios = [r.metrics["mae"] / r.baseline["mae"] for r in results]
    colors = ["#31a354" if x < 1 else "#de2d26" for x in ratios]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bars = ax.barh(names, ratios, color=colors)
    ax.axvline(1.0, color="black", ls="--", lw=1)
    label = "  baseline (predict the training mean)"
    ax.text(1.0, len(names) - 0.45, label, va="bottom", fontsize=9)
    for bar, x in zip(bars, ratios, strict=True):
        ax.text(x + 0.05, bar.get_y() + bar.get_height() / 2, f"{x:.2f}×", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, max(ratios) * 1.15)
    ax.set_xlabel("MLP MAE ÷ baseline MAE  (lower is better)")
    ax.set_title("Does the MLP beat a naive mean prediction?")
    return _save(fig, out)
