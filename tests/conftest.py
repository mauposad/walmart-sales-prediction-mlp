import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """A small synthetic frame shaped like Walmart.csv (3 stores x 40 weeks)."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-02-05", periods=40, freq="7D")
    rows = []
    for store in (1, 2, 36):
        for d in dates:
            cpi = rng.normal(180, 30)
            unemp = rng.normal(8, 1.5)
            fuel = rng.normal(3.3, 0.4)
            sales = 1e6 + 2e3 * cpi - 4e4 * unemp + rng.normal(0, 5e4) + store * 1e4
            rows.append(
                {
                    "Store": store,
                    "Date": d.strftime("%d-%m-%Y"),
                    "Weekly_Sales": sales,
                    "Holiday_Flag": 0,
                    "Temperature": 60.0,
                    "Fuel_Price": fuel,
                    "CPI": cpi,
                    "Unemployment": unemp,
                }
            )
    return pd.DataFrame(rows)
