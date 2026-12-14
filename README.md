# Walmart Weekly Sales: Can a Tiny Neural Network Read the Economy?

[![CI](https://github.com/mauposad/walmart-sales-prediction-mlp/actions/workflows/ci.yml/badge.svg)](https://github.com/mauposad/walmart-sales-prediction-mlp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[View the interactive report →](https://mauposad.github.io/walmart-sales-prediction-mlp/)**

A study of whether a small multilayer perceptron can predict a Walmart store's weekly
sales from three macroeconomic indicators: **CPI**, **unemployment rate** and **fuel price**.
It started as a university deep-learning lab. This repository rebuilds it as a reproducible,
tested pipeline and digs into *why* the original results came out the way they did.

## TL;DR

| Experiment | Scope | Target scaling | MAE | R² | vs. predicting the mean |
|---|---|---|---:|---:|---:|
| Run 1 | All 45 stores | raw $ | $1,037,814 | −3.35 | 2.19× worse |
| Run 2 | All 45 stores | standardized | $440,354 | 0.10 | 7% better |
| Run 3 | Store 36 | raw $ | $364,829 | −41.57 | 7.09× worse |
| Run 4 | Store 36 | standardized | $51,279 | −0.06 | no better |
| + 500 epochs | Store 36 | standardized | **$21,417** | **0.78** | 58% better |
| Linear regression | Store 36 | standardized | **$19,259** | **0.82** | 63% better |
| Linear regression | All 45 stores | standardized | $468,109 | 0.03 | 1% better |

*Held-out 40% random split, seed 1693. "vs. predicting the mean" compares MAE against always predicting the training-set average.*

**Key findings**

1. **Standardize the target, always.** With sales in raw dollars (~$10⁵–10⁶), Adam's small
   steps can't move the output layer far enough, and the network predicts ≈ $0 forever (Runs 1 & 3).
2. **The coursework's "best" model had actually learned nothing.** Run 4 looked like a
   win on RMSE, but it outputs a near-constant ~$378K: exactly what you get by predicting
   the mean. Comparing against a naive baseline exposes this immediately.
3. **It was undertrained, not under-informed.** Store 36 has 85 training rows, so at batch size 50
   100 epochs is only ~200 gradient steps. Training for 500 epochs takes R² from −0.06 to **0.78**.
4. **A linear model is still better.** OLS on the same three features reaches R² 0.82. Within
   one store the relationship is close to linear (CPI vs. sales: r = −0.92), so the MLP adds
   nothing but variance.
5. **Across stores, macro features can't help.** Which store a row belongs to explains **92%**
   of the variance in sales, and none of the three features identifies the store. No model here gets
   past R² 0.10 on all stores; store-level features (size, type, location) would be needed.

> **Caveat.** Store 36's CPI, unemployment and fuel price all trend steadily over 2010–2012,
> so they partly act as a proxy for *time*. The random split (kept from the original
> assignment) lets the model see weeks on both sides of each test week. A chronological split is
> the honest next test (see [Next steps](#next-steps)).

## Results

<p align="center">
  <img src="reports/figures/error_vs_baseline.png" width="780" alt="MLP error as a multiple of the mean-baseline error for each experiment">
</p>

<details>
<summary><b>Notebook replication: predicted vs. actual and loss curves</b></summary>

<img src="reports/figures/notebook/predicted_vs_actual.png" alt="Predicted vs actual, four notebook runs">
<img src="reports/figures/notebook/loss_curves.png" alt="Loss curves, four notebook runs">
</details>

<details>
<summary><b>Extended experiments: longer training and linear regression</b></summary>

<img src="reports/figures/extended/predicted_vs_actual.png" alt="Predicted vs actual, extended runs">
<img src="reports/figures/extended/loss_curves.png" alt="Loss curves, 500-epoch run">
</details>

<details>
<summary><b>Exploratory analysis</b></summary>

<img src="reports/figures/eda/sales_by_store.png" alt="Weekly sales distribution per store">
<img src="reports/figures/eda/store36_features.png" alt="Store 36 predictors vs weekly sales">
<img src="reports/figures/eda/feature_distributions.png" alt="Distributions of CPI, unemployment and fuel price">
</details>

## Data

[Walmart Dataset](https://www.kaggle.com/datasets/yasserh/walmart-dataset) on Kaggle:
6,435 weekly rows for 45 stores, Feb 2010 – Oct 2012.

| Column | Description |
|---|---|
| `Store` | Store number (1–45) |
| `Date` | Week ending date |
| `Weekly_Sales` | **Target**: sales for the week, USD |
| `CPI` | Consumer price index *(predictor)* |
| `Unemployment` | Regional unemployment rate, % *(predictor)* |
| `Fuel_Price` | Regional fuel price, USD/gal *(predictor)* |
| `Holiday_Flag`, `Temperature` | Present but not used, to stay faithful to the assignment |

The data is downloaded at runtime via `kagglehub` and is not committed.

## Model

```
Input(3) ─► Dense(4, ReLU) ─► Dense(2, ReLU) ─► Dense(1, linear)       33 parameters
```

Adam · MSE loss · batch size 50 · 100 epochs (500 in the extended run) · 60/40 random split · seed 1693.
Predictors are always standardized; the target is standardized or not, depending on the run.
All metrics are reported in dollars after inverting the target scaling.

**Changes from the original notebook.** The four "notebook" runs keep its setup, with two
methodological fixes:

- Scalers are **fit on the training split only**. The notebook fit them on all rows before
  splitting, which leaks test-set statistics.
- Every run is compared against a **predict-the-mean baseline**.

## Pipeline

The study runs as four stages. Each stage reads the previous stage's artifacts.

```mermaid
flowchart LR
    A[ingest<br/><sub>download + clean</sub>] --> B[eda<br/><sub>stats + figures</sub>]
    B --> C[train<br/><sub>7 experiments</sub>]
    C --> D[report<br/><sub>static HTML</sub>]
    A -.-> P[(data/processed/<br/>walmart_clean.csv)]
    B -.-> E[(reports/eda.json<br/>figures/eda/)]
    C -.-> R[(reports/results.json<br/>figures/ · models/)]
    D -.-> H[(docs/index.html)]
```

Experiments are declared in [`configs/pipeline.toml`](configs/pipeline.toml). Adding a run means
adding a `[[experiments]]` block; no code changes are needed.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or plain `pip`).

```bash
git clone https://github.com/mauposad/walmart-sales-prediction-mlp.git
cd walmart-sales-prediction-mlp
make install            # uv venv + pip install -e ".[dev]"

make pipeline           # full run, ~4 min on CPU
make quick              # 2-epoch smoke run of every stage, ~30 s
```

Or drive the CLI directly:

```bash
walmart-mlp                          # all stages
walmart-mlp ingest eda               # selected stages
walmart-mlp train --group extended   # only one experiment group
walmart-mlp all -c my_config.toml    # alternate config
```

The dataset is public, but `kagglehub` may ask for
[Kaggle credentials](https://github.com/Kaggle/kagglehub#authenticate) on some machines.

## Project structure

```
├── configs/pipeline.toml        # experiments + artifact paths
├── src/walmart_mlp/
│   ├── data.py                  # download, validate, clean
│   ├── model.py                 # MLP definition, experiment runner, metrics
│   ├── plots.py                 # matplotlib figures
│   ├── config.py                # TOML → typed config
│   ├── cli.py                   # `walmart-mlp` entry point
│   └── pipeline/                # ingest · eda · train · report stages
├── tests/                       # pytest, synthetic data, no network needed
├── reports/                     # committed results.json, eda.json, figures
├── docs/                        # generated static report (GitHub Pages)
└── Makefile
```

## Testing

```bash
make test    # 14 tests: data cleaning, architecture, train-only scaling,
             # determinism, linear model, end-to-end pipeline smoke run
make lint    # ruff check + ruff format --check
```

CI runs both on every push using synthetic data, so no Kaggle access is required.

## Next steps

- **Chronological split.** Train on 2010–2011 and test on 2012 to remove the time-proxy effect.
- **Calendar features.** Week of year and `Holiday_Flag` capture seasonality, which is the
  biggest week-to-week driver of retail sales.
- **Store-aware modelling.** Use one-hot or embedded store IDs, or cluster stores by sales level
  (as the original lab suggested), to address the 92% between-store variance.
- **Wider network + early stopping.** A 2-unit ReLU layer is prone to dead units; the plateaus
  in the 500-epoch predictions point to exactly that.

## License

[MIT](LICENSE). Dataset © its Kaggle author, used here for educational purposes.
