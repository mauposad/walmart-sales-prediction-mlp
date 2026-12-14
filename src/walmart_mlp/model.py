"""Model definition and the experiment runner.

Each experiment reproduces the setup from the original coursework notebook:

* Predictors: CPI, Unemployment, Fuel_Price (always standardized).
* Target: Weekly_Sales, either in raw dollars or standardized.
* Architecture: Dense(4, relu) -> Dense(2, relu) -> Dense(1, linear).
* Adam optimizer, MSE loss, 100 epochs, batch size 50.
* Random 60/40 train/test split with seed 1693.

Two methodological fixes over the notebook version:

1. Scalers are fit on the training split only (the notebook fit them on the full
   data before splitting, which leaks test-set statistics).
2. A naive "predict the training mean" baseline is reported alongside each run,
   so the MLP's error can be judged against something meaningful.

Experiments can also use ``model="linear"`` (ordinary least squares on the same
standardized features) as a reference point for the network.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import FEATURES, SEED, TARGET


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    standardize_target: bool
    store: int | None = None  # None = all stores
    model: str = "mlp"  # "mlp" | "linear"
    group: str = "notebook"
    epochs: int = 100
    batch_size: int = 50
    test_size: float = 0.4
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.model not in ("mlp", "linear"):
            raise ValueError(f"Unknown model type {self.model!r}")

    @property
    def slug(self) -> str:
        scope = f"store{self.store}" if self.store else "all"
        parts = [scope, "std" if self.standardize_target else "raw"]
        if self.model == "linear":
            parts.append("linear")
        elif self.epochs != 100:
            parts.append(f"{self.epochs}ep")
        return "_".join(parts)


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    metrics: dict[str, float]
    baseline: dict[str, float]
    history: dict[str, list[float]]
    y_test: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)
    n_train: int = 0
    n_test: int = 0

    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "slug": self.config.slug,
            "metrics": self.metrics,
            "baseline": self.baseline,
            "history": self.history,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "y_test": self.y_test.round(2).tolist(),
            "y_pred": self.y_pred.round(2).tolist(),
        }


def set_seeds(seed: int = SEED) -> None:
    import keras

    keras.utils.set_random_seed(seed)  # seeds python, numpy and tensorflow


def build_mlp(n_features: int = len(FEATURES)):
    """The 3 -> 4 -> 2 -> 1 network from the coursework."""
    import keras
    from keras import layers

    keras.backend.clear_session()  # avoid graph build-up / retracing across runs
    model = keras.Sequential(
        [
            keras.Input(shape=(n_features,)),
            layers.Dense(4, activation="relu", name="hidden_1"),
            layers.Dense(2, activation="relu", name="hidden_2"),
            layers.Dense(1, activation="linear", name="output"),
        ],
        name="walmart_mlp",
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def split_and_scale(df: pd.DataFrame, cfg: ExperimentConfig):
    """Filter, split and scale. Scalers are fit on the training split only."""
    if cfg.store is not None:
        df = df[df["Store"] == cfg.store]
    if df.empty:
        raise ValueError(f"No rows for store {cfg.store}")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[[TARGET]].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed
    )

    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train) if cfg.standardize_target else None
    return X_train, X_test, y_train, y_test, x_scaler, y_scaler


def run_experiment(df: pd.DataFrame, cfg: ExperimentConfig, verbose: int = 0):
    """Train one configuration and evaluate it on the held-out split (in dollars)."""
    set_seeds(cfg.seed)
    X_train, X_test, y_train, y_test, x_scaler, y_scaler = split_and_scale(df, cfg)

    Xtr, Xte = x_scaler.transform(X_train), x_scaler.transform(X_test)
    ytr = y_scaler.transform(y_train) if y_scaler else y_train
    yte = y_scaler.transform(y_test) if y_scaler else y_test

    if cfg.model == "linear":
        model = LinearRegression().fit(Xtr, ytr)
        history: dict[str, list[float]] = {}
        pred = model.predict(Xte).reshape(-1, 1)
    else:
        model = build_mlp(Xtr.shape[1])
        hist = model.fit(
            Xtr,
            ytr,
            validation_data=(Xte, yte),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            verbose=verbose,
        )
        history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        pred = model.predict(Xte, verbose=0)
    if y_scaler:
        pred = y_scaler.inverse_transform(pred)

    y_true, y_hat = y_test.ravel(), pred.ravel()
    baseline_pred = np.full_like(y_true, y_train.mean())

    result = ExperimentResult(
        config=cfg,
        metrics=regression_metrics(y_true, y_hat),
        baseline=regression_metrics(y_true, baseline_pred),
        history=history,
        y_test=y_true,
        y_pred=y_hat,
        n_train=len(X_train),
        n_test=len(X_test),
    )
    return result, model, x_scaler, y_scaler
