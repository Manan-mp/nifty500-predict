# Results v1: baseline + LightGBM (archived)

This file keeps the results that were in the README at commit `c71fbb5`
("Nifty 500 next-candle predictor: baseline + LightGBM"), together with the methodology that
produced them. The README has since been updated with a re-run (v2, see the comparison at the
end). The original output files are kept in [`results_v1/`](results_v1/).

* **Run:** full Nifty 500, generated 2026-12-05T22:07:53, training + evaluation of all
  timeframes took 1.5 min.
* **Raw metrics:** [`results_v1/metrics.json`](results_v1/metrics.json)

## Methodology

### Task and labels

Given the candles up to time *t* for a stock, classify the next candle *t+1*. With
r = next-candle return and ATR% = ATR(14) / close at time t:

| Class | Rule |
|---|---|
| Up | r > 0.5 × ATR% |
| Down | r < −0.5 × ATR% |
| Neutral | otherwise |

### Data

* Universe: the official Nifty 500 constituents CSV (`data/nifty500.csv`). The `Industry`
  column supplies the sector.
* Prices: Yahoo Finance via `yfinance`, auto-adjusted, batches of 50 with retries. Context
  series: `^NSEI` (Nifty 50) and `^INDIAVIX`.
* Times in Asia/Kolkata. Intraday data limited to the 09:15–15:30 session.
* History: 5m and 15m 60 days, 1h 730 days, 1d 10 years.

### Features (all scale-free)

| Group | Features |
|---|---|
| Returns | log returns over 1, 3, 6, 12 candles |
| Momentum and trend | RSI(14), MACD histogram / close, distance from EMA20 and EMA50 |
| Volatility | ATR(14) / close, 20-candle return volatility, (high − low) / close, Bollinger %B |
| Volume | z-score of log volume over 20 candles |
| Time | time of day and day of week, sine/cosine encoded |
| Market context | Nifty 50 1- and 6-candle return and RSI, India VIX level and change, stock minus Nifty return |
| Sector | industry as a LightGBM categorical feature |
| Multi-timeframe | 5m/15m get 1h and 1d indicators; 1h gets 1d indicators (closed candles only) |

### Splits and leakage control

* Unique timestamps split 70 / 15 / 15 (train / val / test) in time order, with 64 empty
  candles between splits.
* Model fitted on train. Early stopping, calibration and the threshold use val. Test used once.
* Higher-timeframe features shifted by one candle, then merged with
  `merge_asof(direction="backward")`.
* `tests/test_no_leakage.py` checks split order and gaps, higher-timeframe closing times,
  causality and that labels are not features.

### Models

| Model | Details |
|---|---|
| Majority baseline | Always predicts the most common training class (Neutral). |
| LightGBM | One global multiclass model per timeframe, all stocks pooled. `num_leaves` 63, `learning_rate` 0.05, `min_data_in_leaf` 200, feature/bagging fraction 0.8, L2 1.0, up to 1500 rounds, early stopping after 50 rounds on validation loss. Balanced class sample weights. Seed 42. |
| Calibration | Temperature scaling fitted on val, then a confidence threshold searched over 0.50–0.80 on val, maximising accuracy × coverage^0.25 and ignoring thresholds under 5% coverage. |

### Backtest

Long the confident Up signals, short the confident Down signals, hold one candle, 0.05% cost
per side, trades in the same candle equal-weighted. Entry at the signal candle's close. No
slippage, market impact or shorting constraints.

## Results (v1)

**Data used**

| Timeframe | Stocks | Train rows | Val rows | Test rows | Test period |
|---|---:|---:|---:|---:|---|
| 5m | 492 | 1,469,163 | 315,882 | 316,698 | 2026-11-23 → 2026-12-04 |
| 15m | 492 | 452,933 | 97,412 | 97,851 | 2026-11-25 → 2026-12-04 |
| 1h | 492 | 1,512,962 | 357,517 | 358,852 | 2026-07-03 → 2026-12-04 |
| 1d | 495 | 604,336 | 153,717 | 167,580 | 2025-07-11 → 2026-12-03 |

**Classification on the test set**

| Timeframe | Model | Accuracy | Macro-F1 | Accuracy when confident | Coverage |
|---|---|---:|---:|---:|---:|
| 5m | Majority baseline | 64.0% | 0.260 | 64.0% | 100.0% |
| 5m | LightGBM (raw) | 44.8% | 0.373 | 43.0% | 5.0% |
| 5m | LightGBM (calibrated) | 44.8% | 0.373 | 43.4% | 8.9% |
| 15m | Majority baseline | 66.2% | 0.265 | 66.2% | 100.0% |
| 15m | LightGBM (raw) | 52.5% | 0.397 | 45.5% | 6.3% |
| 15m | LightGBM (calibrated) | 52.5% | 0.397 | 57.2% | 40.3% |
| 1h | Majority baseline | 65.2% | 0.263 | 65.2% | 100.0% |
| 1h | LightGBM (raw) | 52.5% | 0.419 | 68.0% | 24.2% |
| 1h | LightGBM (calibrated) | 52.5% | 0.419 | 65.8% | 31.9% |
| 1d | Majority baseline | 61.7% | 0.254 | 61.7% | 100.0% |
| 1d | LightGBM (raw) | 35.5% | 0.327 | 27.6% | 5.3% |
| 1d | LightGBM (calibrated) | 35.5% | 0.327 | 28.9% | 7.4% |

Confidence thresholds picked on validation: 0.50 on every timeframe.

**Backtest on the test set**

| Timeframe | Trades | Win rate | Strategy return | Strategy Sharpe | Max drawdown | Buy & hold return | Buy & hold Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5m | 21,734 | 34.1% | -19.7% | -31.89 | -20.3% | 0.6% | 1.65 |
| 15m | 15,567 | 37.7% | -7.4% | -11.51 | -8.1% | 0.6% | 1.80 |
| 1h | 39,893 | 48.7% | -0.7% | 0.01 | -15.9% | -1.1% | -0.11 |
| 1d | 11,548 | 51.3% | 283.4% | 3.14 | -23.4% | 8.8% | 0.47 |

**Top 5 features (LightGBM gain)**

- **5m**: `tod_cos` (17.9%), `vix_level` (11.4%), `mkt_ret_1` (11.3%), `mkt_ret_6` (11.1%), `tod_sin` (10.0%)
- **15m**: `tod_cos` (18.9%), `mkt_ret_1` (14.4%), `mkt_rsi` (11.7%), `vix_level` (11.5%), `vix_chg` (11.4%)
- **1h**: `tod_sin` (25.5%), `tod_cos` (19.6%), `mkt_rsi` (9.2%), `mkt_ret_6` (8.9%), `vix_level` (8.7%)
- **1d**: `mkt_ret_1` (19.5%), `vix_level` (17.0%), `vix_chg` (15.9%), `mkt_rsi` (15.2%), `mkt_ret_6` (13.0%)

| Timeframe | Confusion matrices | Equity curve |
|---|---|---|
| 5m | ![](results_v1/confusion_5m.png) | ![](results_v1/equity_5m.png) |
| 15m | ![](results_v1/confusion_15m.png) | ![](results_v1/equity_15m.png) |
| 1h | ![](results_v1/confusion_1h.png) | ![](results_v1/equity_1h.png) |
| 1d | ![](results_v1/confusion_1d.png) | ![](results_v1/equity_1d.png) |

## Why v1 was superseded

The LightGBM module (`src/models/lgbm.py`) was never committed: the `.gitignore` line
`models/` also matched `src/models/`. On 2026-12-06 the module was rewritten from the README
specification and the call sites in `src/train.py`, the ignore rule was narrowed to `/models/`,
and the pipeline was re-run on a fresh download (v2).

The fresh download produced the **same data** (identical stocks, row counts, test periods and
baseline scores), so every difference below comes from the rewritten model code.

| TF | Calibrated accuracy | Macro-F1 | Acc. when confident | Coverage | Best iteration | Strategy return |
|---|---|---|---|---|---|---|
| 5m | 44.8 → 45.0% | 0.373 → 0.376 | 43.4 → 42.7% | 8.9 → 9.3% | 74 → 75 | −19.7 → −23.3% |
| 15m | identical | identical | identical | identical | 37 → 37 | identical (−7.4%) |
| 1h | 52.5 → 52.7% | 0.419 → 0.420 | 65.8 → 65.9% | 31.9 → 31.8% | 59 → 58 | −0.7 → +8.0% |
| 1d | 35.5 → 36.7% | 0.327 → 0.335 | 28.9 → 33.0% | 7.4 → 8.0% | 62 → 83 | 283 → 343% |

15m reproduced exactly, so the rewrite matches the original algorithm. The other timeframes
stop training at slightly different points, likely because of a small difference in
validation weighting during early stopping. Classification metrics are stable (within 1–4
points). The backtests are not: 1h flips from a loss to a gain and 1d moves by 60 points on
changes that barely touch accuracy. Treat the backtest figures, especially 1d, as fragile.
