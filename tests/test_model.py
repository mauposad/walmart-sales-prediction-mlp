import numpy as np
import pytest

from walmart_mlp import data
from walmart_mlp.config import load_config
from walmart_mlp.model import (
    ExperimentConfig,
    build_mlp,
    regression_metrics,
    run_experiment,
    split_and_scale,
)


def test_architecture_matches_coursework():
    model = build_mlp(3)
    assert [layer.units for layer in model.layers] == [4, 2, 1]
    assert model.layers[-1].get_config()["activation"] == "linear"
    assert model.count_params() == (3 * 4 + 4) + (4 * 2 + 2) + (2 * 1 + 1)


def test_config_replicates_the_four_notebook_runs():
    cfg = load_config()
    notebook = [e for e in cfg.experiments if e.group == "notebook"]
    combos = {(e.store, e.standardize_target, e.model, e.epochs) for e in notebook}
    assert combos == {
        (None, False, "mlp", 100),
        (None, True, "mlp", 100),
        (36, False, "mlp", 100),
        (36, True, "mlp", 100),
    }
    assert all(e.seed == 1693 for e in cfg.experiments)


def test_unknown_model_type_is_rejected():
    with pytest.raises(ValueError, match="model"):
        ExperimentConfig("t", True, model="xgboost")


def test_scalers_are_fit_on_training_split_only(raw_df):
    df = data.clean(raw_df)
    cfg = ExperimentConfig("t", standardize_target=True)
    X_train, X_test, y_train, _, x_scaler, y_scaler = split_and_scale(df, cfg)
    np.testing.assert_allclose(x_scaler.mean_, X_train.mean(axis=0))
    np.testing.assert_allclose(y_scaler.mean_, y_train.mean(axis=0))
    assert len(X_test) == pytest.approx(0.4 * len(df), abs=1)


def test_store_filter(raw_df):
    df = data.clean(raw_df)
    X_train, X_test, *_ = split_and_scale(df, ExperimentConfig("t", False, store=36))
    assert len(X_train) + len(X_test) == 40
    with pytest.raises(ValueError):
        split_and_scale(df, ExperimentConfig("t", False, store=999))


def test_regression_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y, y) == {"rmse": 0.0, "mae": 0.0, "r2": 1.0}


def test_run_experiment_end_to_end_is_deterministic(raw_df):
    df = data.clean(raw_df)
    cfg = ExperimentConfig("t", standardize_target=True, epochs=3)
    r1, *_ = run_experiment(df, cfg)
    r2, *_ = run_experiment(df, cfg)
    assert r1.n_test == len(r1.y_pred) == len(r1.y_test)
    assert len(r1.history["loss"]) == 3
    np.testing.assert_allclose(r1.y_pred, r2.y_pred)
    # predictions are returned in dollars, not standardized units
    assert r1.y_pred.mean() > 1e5


def test_linear_experiment(raw_df):
    df = data.clean(raw_df)
    result, *_ = run_experiment(df, ExperimentConfig("t", True, store=36, model="linear"))
    assert result.history == {}
    # synthetic sales are linear in CPI/unemployment, so OLS should fit well
    assert result.metrics["r2"] > 0.5
    assert result.metrics["mae"] < result.baseline["mae"]
