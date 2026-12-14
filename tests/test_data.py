import numpy as np
import pandas as pd
import pytest

from walmart_mlp import data


def test_clean_parses_dates_and_sorts(raw_df):
    df = data.clean(raw_df.sample(frac=1, random_state=0))
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])
    assert df["Date"].min() == pd.Timestamp("2010-02-05")
    assert df.groupby("Store")["Date"].apply(lambda s: s.is_monotonic_increasing).all()


def test_clean_drops_rows_with_missing_values(raw_df):
    raw_df.loc[0, "CPI"] = np.nan
    assert len(data.clean(raw_df)) == len(raw_df) - 1


def test_clean_rejects_missing_columns(raw_df):
    with pytest.raises(ValueError, match="CPI"):
        data.clean(raw_df.drop(columns="CPI"))


def test_load_from_explicit_path(raw_df, tmp_path):
    path = tmp_path / "Walmart.csv"
    raw_df.to_csv(path, index=False)
    assert len(data.load(path)) == len(raw_df)
