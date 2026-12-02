# Electricity Price & Load Forecasting — Greek Day-Ahead Market

Machine-learning forecasting of **hourly Day-Ahead Market (DAM) prices** and **electricity load** for the Greek power system, built for the real constraint of the market: every forecast for day *D* must be produced with information available at gate closure (**D-1, 12:00 CET**).

This repository contains the code, results and LaTeX source of my diploma thesis, plus the stricter forecasting engine I kept building after it.

| | |
|---|---|
| **Thesis** | *Electricity Price and Load Forecasting in the Greek Day-Ahead Market with Machine Learning Methods* ([PDF](thesis/A_Solomos_Thesis.pdf)) |
| **Institution** | University of Patras, Department of Electrical & Computer Engineering |
| **Supervisor** | Prof. Alexios Birbas |
| **Presented** | 1 July 2026 |
| **Author** | Angelos Solomos · [LinkedIn](https://www.linkedin.com/in/aggelos-solomos/) |

---

## The problem

The Greek DAM clears once a day for the 24 hours of the next day. A useful forecast must therefore predict 24 hourly values at once, without seeing any of them, and must never use data published after gate closure. The thesis asks which **forecasting strategy** and which **training regime** give reliable 24-hour forecasts under these rules, and how they behave when the market changes regime.

## Data

A unified hourly dataset built from public sources:

| Source | Variables |
|---|---|
| ENTSO-E Transparency Platform | DAM prices (BZN\|GR), actual load, generation per technology (15-min → hourly), day-ahead wind/solar/generation forecasts |
| IPTO (ADMIE) | Day-ahead load forecast |
| Open-Meteo API | Weather for 6 Greek locations |
| Investing.com | Dutch TTF natural-gas price (daily) |
| EU ETS futures | CO₂ allowance price (daily) |

Final processed tables: `hourly.parquet` (price, 80,126 rows × 153 columns, Jan 2017 – Mar 2026) and `hourly_load.parquet` (load, 98,054 rows × 134 columns, Jan 2015 – Mar 2026). Features include target lags, calendar variables, rolling statistics, missing-value indicators, exogenous market and weather drivers, and dense intraday lags (`y_lag4…23`) for the multi-step strategies.

## Methodology

- **4 forecasting strategies** for a 24-hour horizon:
  - **Teacher-Forcing (TF)**: one-step model fed with actual past values. Used as an oracle upper bound, since it is not achievable in a real DAM.
  - **Recursive**: one-step model rolled forward on its own predictions.
  - **MIMO**: a single model that outputs all 24 hours.
  - **Direct**: an independent model per horizon step.
- **2 training regimes:** static training, and **monthly walk-forward retraining** on an expanding window (cutoffs 30/11/2025, 31/12/2025, 31/01/2026).
- **5 algorithms:** LightGBM, XGBoost, Random Forest, SVR, MLP. Hyper-parameters are tuned with Optuna, and an inverse-MAE weighted ensemble (Ensemble-Best3) is also evaluated.
- **Scheduled sampling** for the recursive models, which trains them on their own predictions to reduce error accumulation.
- **Baselines:** Naive-24 (same hour, previous day) and Naive-1.
- **Evaluation:** MAE, RMSE and sMAPE on **Q1 2026 (1 Dec 2025 – 28 Feb 2026, 2,160 hours)**, plus a December 2025 window.
- **Statistical testing:** pairwise Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction and Holm-Bonferroni adjustment for multiple comparisons.
- **Interpretability:** feature-importance analysis per strategy and per algorithm.

## Results (Q1 2026, 24-hour horizon)

| Strategy | Price MAE (€/MWh) | Load MAE (MW) |
|---|---:|---:|
| Walk-forward monthly, TF Ensemble † | 10.491 | 67.729 |
| **Walk-forward monthly, Recursive** (XGBoost + scheduled sampling) | **18.534** | **70.641** |
| Static, TF Ensemble † | 14.478 | 96.751 |
| Static, Recursive (best single model) | 20.094 | 102.961 |
| MIMO (best ensemble) | 20.896 | 217.088 |
| Naive-24 (realistic baseline) | 21.638 | 343.130 |
| Naive-1 (TF-type baseline) | 15.433 | 267.151 |

† Oracle reference: uses actual recent values that are not available at gate closure.

**Key findings**

- **The training regime and strategy matter more than the algorithm.** Monthly walk-forward retraining reduced the error of the best LightGBM reference model to **10.46 €/MWh (price)** and **69.4 MW (load)**, about **28% and 29% lower** than static training.
- **Recursive forecasting with monthly retraining is the recommended operational setup.** For load it comes close to the oracle (Diebold-Mariano: no significant difference, p = 0.769). MIMO and Direct were significantly worse than every one-step strategy (p < 0.001).
- **Gradient boosting (LightGBM, XGBoost) was the most stable;** SVR was the least robust under distribution shift.
- **Regime shift stress test:** in February 2026 the price fell from 110 ± 34 to 57 €/MWh while volatility rose to ±45 €/MWh. Static models degraded sharply, and Teacher-Forcing gained the most from retraining (sMAPE −4.5 points). Load stayed within its usual range, so retraining gave only a marginal gain.
- **Dense intraday lags help the multi-step strategies** (MIMO: MLP −22.3%, XGBoost −7.9%). In the recursive strategy their effect is limited and depends on scheduled sampling.
- **The strategy decides what information a model uses.** The weight of `y_lag1` drops from 88% under Teacher-Forcing to 1–5% under MIMO, where long lags and exogenous drivers take over.

**Limitations (stated in the thesis):**

- TTF gas prices for Nov 2025 – Feb 2026 were interpolated, which introduces look-ahead into that feature.
- SVR was trained on a 5,000-sample subset.
- Evaluation covers one quarter.
- Hourly generation was aggregated by sum instead of mean.

## After the thesis: a stricter, leakage-free engine (work in progress)

After submitting the thesis I kept working on the problem with one goal: make every number trustworthy enough for real trading use.

- **Unified engine:** [`src/master_forecast.py`](src/master_forecast.py) runs one availability logic for all algorithms. It covers the DAM, intraday and forward (≤ 1 week) markets, the recursive, direct and seq2seq strategies (teacher-forcing only as a labelled diagnostic), and static, monthly and weekly retraining.
- **Explicit information clock** ([`src/feature_availability.py`](src/feature_availability.py)):
  - Price is anchored at 23:00 D-1, because all D-1 auction prices are known.
  - Load is anchored at about 11:00 D-1, because actual load is published with a delay.
- **Validation hardening:**
  - Timestamp alignment across all data sources (CET/CEST).
  - An availability-enforcement layer that also freezes cross-variable lags (generation, load) at the cutoff.
  - "Poisoning" tests that corrupt every value after the cutoff and check that forecasts do not change ([`src/check_crosslag_fairness.py`](src/check_crosslag_fairness.py)).
- **Pre-flight protocol for every new data source:** check publication time against gate closure, run a cross-correlation lag scan and check the hour-of-day profile. This protocol caught a leak where same-day neighbouring-market prices, which are published after gate closure, looked like a large improvement. They were removed.
- **Benchmarks and tooling:**
  - LEAR (LASSO-estimated autoregressive), the standard statistical benchmark in the price-forecasting literature, integrated as an algorithm.
  - Feature-group ablations ([`src/run_ablation.py`](src/run_ablation.py)) with a strict acceptance rule: |ΔMAE| > 0.15 €/MWh and the same sign in at least 2 independent conditions.
  - Split-conformal prediction intervals ([`src/conformal.py`](src/conformal.py)).

**Status:** results from this engine are being re-run on the corrected data. Earlier engine numbers measured before these fixes have been withdrawn, so no new headline is reported until the re-ablation is complete. The thesis results above are reported exactly as in the thesis.

## Interactive dashboard

The [`dashboard/`](dashboard/) folder is a React + TypeScript + Vite app (Recharts) for comparing every model. You can filter by task (price/load), strategy (TF / Rec / MIMO / Direct), period (Dec 2025 / Q1 2026) and view (All / ML / Baselines / Best), sort by MAE, RMSE or sMAPE, and export the metrics to CSV.

## Repository structure

```
src/            data pipeline, training, tuning, evaluation, DM tests, feature importance,
                and the post-thesis engine (master_forecast, feature_availability, run_ablation, ...)
data/processed/ processed hourly datasets (Parquet, Git LFS); data/raw/ is not tracked
results/        result tables (CSV)
runs/           per-experiment forecast outputs (JSON)
reports/        HTML/PNG reports
scripts/        batch runners
dashboard/      React dashboard
thesis/         LaTeX source and final PDF
```

## Running

Python 3 with `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `torch`, `optuna`, `statsmodels`, `holidays`, `entsoe-py`, `pyarrow` and `matplotlib`. ENTSO-E downloads need an `ENTSOE_API_KEY` environment variable.

```bash
# Build the processed dataset
python -m src.data hourly --task price
python -m src.data hourly --task load

# Thesis evaluation: monthly walk-forward retraining on Q1 2026
python -m src.eval_monthly_retrain hourly --task price --strategies tf,rec --save_json

# Pairwise Diebold-Mariano tests
python -m src.dm_test

# Post-thesis engine: LightGBM, price, DAM, recursive, strict gate
python -m src.master_forecast --algo lgbm --task price --market dam --retrain static \
    --train_end "2025-11-30 23:00" --test_start "2025-12-01 00:00" --test_end "2025-12-31 23:00" \
    --features default --out_json out.json
```

---

*Code comments and internal design notes are mostly in Greek. The thesis has an English abstract.*
