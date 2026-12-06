# Nifty 500 Stock Movement Predictor

Predicts the direction of the **next candle** (Up / Down / Neutral) for every Nifty 500 stock on
four timeframes (**5m, 15m, 1h, 1d**), so you get a signal without looking at charts. It includes a
Gradio dashboard with a per-stock predictor, a market-wide scanner and a model-performance page.

> **Educational project, not financial advice.**

---

## 1. Problem statement and approach

Given the candles up to time *t* for a stock, classify the next candle *t+1*:

| Class | Rule (r = next-candle return, ATR% = ATR(14) / close at time t) |
|---|---|
| **Up** | r > 0.5 × ATR% |
| **Down** | r < −0.5 × ATR% |
| **Neutral** | otherwise (the move is too small to matter) |

Because the threshold scales with each stock's own volatility, one rule works for calm
large caps and volatile small caps alike.

One **global LightGBM model per timeframe** is trained on all ~500 stocks pooled together. Its
probabilities are **calibrated** (temperature scaling) and compared with a **majority-class
baseline**. A prediction becomes a tradeable signal only when its confidence clears a threshold
tuned on validation data. Below the threshold, the app shows "No signal".

```mermaid
flowchart LR
    A[Nifty 500 list<br/>niftyindices.com / NSE] --> B[yfinance batched download<br/>5m · 15m · 1h · 1d<br/>+ Nifty 50 + India VIX]
    B --> C[(Parquet cache<br/>data/raw_tf.parquet)]
    C --> D[Raw inputs only<br/>past close returns, volume changes,<br/>Nifty returns, VIX, time, sector<br/>no OHLC bars, no indicators]
    C --> E[Higher-timeframe context<br/>1h / 1d, closed candles only]
    D --> F[Labels<br/>Up / Down / Neutral<br/>vs 0.5 × ATR%]
    E --> F
    F --> G[Time split<br/>70 / 15 / 15 with gaps]
    G --> H[Majority baseline]
    G --> I[LightGBM<br/>one global model per timeframe]
    I --> J[Temperature scaling<br/>+ threshold on val, top k per candle]
    H --> K[Test metrics + backtest<br/>results/metrics.json]
    J --> K
    J --> L[Live predict / scan]
    L --> M[Gradio app]
    K --> M
```

## 2. Data sources and limits

* **Universe:** the official Nifty 500 constituents CSV from niftyindices.com (NSE archive as a
  fallback), cached in `data/nifty500.csv`, which is shipped in the repo. The Yahoo ticker is
  `SYMBOL.NS`. The CSV's `Industry` column supplies each stock's sector.
* **Prices:** Yahoo Finance via `yfinance`, auto-adjusted for splits and dividends, downloaded in
  batches of 50 with retries. Tickers that fail are logged in `data/download_report.json`. Recent
  IPOs, which fail on the full period, are retried with shorter periods.
* **Context:** `^NSEI` (Nifty 50) and `^INDIAVIX` on every timeframe.
* Times are converted to **Asia/Kolkata**. Intraday data is limited to the 09:15–15:30 session.

| Interval | History Yahoo allows | What that means here |
|---|---|---|
| 5m | 60 days | ~60 trading days |
| 15m | 60 days | ~60 trading days |
| 1h | 730 days | ~2 years |
| 1d | 10 years (requested) | full daily history |

Yahoo intraday data for NSE can be **delayed by about 15 minutes**, and the app says so.

## 3. Features

**Core principle: the model predicts without seeing candlesticks or precomputed indicators.**
It never gets open/high/low bars, RSI, MACD, Bollinger bands, moving averages or any other
indicator. It sees only raw close-to-close returns and volume changes of past candles, each
lag as its own input, and learns its own patterns from them. The app and API follow the same
rule: they show the prediction only. All inputs are scale-free, so a ₹50 stock and a
₹50,000 stock look alike to the model.

| Group | Features |
|---|---|
| Returns | one-candle log close return for each of the last 12 candles (`r_lag0` … `r_lag11`) |
| Volume | one-candle change in log(1 + volume) for each of the last 6 candles (`dv_lag0` … `dv_lag5`) |
| Time | time of day (intraday) and day of week, sine/cosine encoded |
| Market context | Nifty 50 one-candle return for each of the last 6 candles, India VIX close level and change |
| Sector | industry as a LightGBM categorical feature |
| Multi-timeframe | 5m and 15m also get the last 3 closed-candle returns and the latest volume change from **1h and 1d**; 1h gets them from **1d** |

High and low prices are used outside the model only: for the label's Neutral band (0.5 ×
ATR, part of the target definition) and to detect circuit-locked candles in the backtest.
`tests/test_no_leakage.py` checks that no indicator or OHLC-derived input reaches the model.

## 4. Models

| Model | Details |
|---|---|
| **Majority baseline** | Always predicts the most common class in the training data (Neutral). It sets the bar for raw accuracy. |
| **LightGBM** | One global multiclass model per timeframe, trained on all stocks pooled. Sector is a categorical feature, classes are balanced with sample weights, and training stops early on the validation loss. Feature importance (gain) is saved. |
| **Calibration and policy** | Temperature scaling fitted on validation. Trading rule: top k above a confidence threshold. In each candle, only Up/Down calls with confidence at or above the threshold qualify, and at most the k = 10 most confident of them are traded (ranked by model confidence only), each with 1/10 of capital. k is fixed. The threshold (0.34–0.80, step 0.02) is picked on validation by backtest Sharpe after costs. To keep the pick off isolated lucky grid cells, each threshold is scored by the mean Sharpe over thresholds within ±2 grid steps, and it must have at least 200 validation trades and positive Sharpe in at least 2 of 3 consecutive validation sub-periods. If no threshold passes, that model abstains (no signals). Only Up/Down calls above the threshold are signals; confident Neutral calls are not. |

A transformer sequence model was in the original plan but is **left out of this version** on
purpose. The project stops at the baseline and LightGBM (see Future work).

## 5. Leakage prevention

* **Time splits, never shuffled.** Unique timestamps across all stocks are split 70 / 15 / 15
  (train / val / test), with **64 empty candles between splits**. That covers the longest
  look-back (12 return lags, the label's ATR(14)) and the one-candle label horizon.
* **Train-only fitting.** The model is fitted on train. Early stopping, calibration and the
  threshold use val. Test is used once, for the final numbers.
* **Closed higher-timeframe candles only.** Higher-timeframe features are shifted by one candle
  and then merged with `merge_asof(direction="backward")`. A 5m candle at 10:20 therefore sees
  the 1h candle that closed at 10:15, never the one still forming.
* **`tests/test_no_leakage.py`** (run with `pytest -q`) checks that:
  * split dates are in order, with the gap;
  * every higher-timeframe value comes from a candle that **closed at or before** the row's
    start time (checked on synthetic and real data);
  * features at time *t* are identical whether or not future candles exist (causality);
  * labels and forward returns are not among the features.

  As a sanity check, removing the one-candle shift makes the higher-timeframe test fail.
* **Live prediction** drops the candle that is still forming and builds features with the
  **same code** as training.

## 6. Results

<!-- RESULTS_START -->
_Auto-generated by `scripts/update_readme.py` from `results/metrics.json` (full run, generated 2026-12-06T17:20:01). Training + evaluation of all timeframes took 11.0 min._

**Data used**

| Timeframe | Stocks | Train rows | Val rows | Test rows | Test period |
|---|---:|---:|---:|---:|---|
| 5m | 492 | 1,469,575 | 315,882 | 316,698 | 2026-11-23 → 2026-12-04 |
| 15m | 492 | 453,349 | 97,412 | 97,851 | 2026-11-25 → 2026-12-04 |
| 1h | 492 | 1,497,458 | 353,729 | 357,923 | 2026-07-03 → 2026-12-04 |
| 1d | 495 | 604,336 | 153,717 | 167,580 | 2025-07-11 → 2026-12-03 |

**Classification on the test set**

| Timeframe | Model | Accuracy | Macro-F1 | Signal precision (confident Up/Down calls) | Coverage (share of candles with a signal) |
|---|---|---:|---:|---:|---:|
| 5m | Majority baseline | 64.0% | 0.260 | n/a | 0.0% |
| 5m | LightGBM (raw) | 45.5% | 0.377 | 45.4% | 0.0% |
| 5m | LightGBM (calibrated) | 45.5% | 0.377 | 41.6% | 0.4% |
| 15m | Majority baseline | 66.2% | 0.265 | n/a | 0.0% |
| 15m | LightGBM (raw) | 52.4% | 0.402 | n/a | 0.0% |
| 15m | LightGBM (calibrated) | 52.4% | 0.402 | 23.9% | 0.5% |
| 1h | Majority baseline | 65.2% | 0.263 | n/a | 0.0% |
| 1h | LightGBM (raw) | 52.7% | 0.421 | n/a | 0.0% |
| 1h | LightGBM (calibrated) | 52.7% | 0.421 | 62.5% | 0.0% |
| 1d | Majority baseline | 61.7% | 0.254 | n/a | 0.0% |
| 1d | LightGBM (raw) | 36.9% | 0.339 | 26.2% | 10.3% |
| 1d | LightGBM (calibrated) | 36.9% | 0.339 | 25.2% | 13.6% |

Confidence thresholds picked on validation together with the position cap: 5m: 0.64, 15m: 0.78, 1h: 0.78, 1d: 0.48. The pick maximises backtest Sharpe after costs averaged over neighbouring thresholds (±2 grid steps) and must be profitable in at least 2 of 3 validation sub-periods; if nothing passes, the model abstains (no trades). The majority baseline never calls Up or Down, so it has no signals.

**Backtest on the test set** (long confident Up, short confident Down, hold one candle, 0.05% cost per side, entries on circuit-locked candles skipped, each position capped at a share of capital picked on validation)

| Timeframe | Cap per position | Trades | Skipped (circuit) | Avg exposure | Win rate | Strategy return | Strategy Sharpe | Max drawdown | Buy & hold return | Buy & hold Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5m | 20.0% | 1,200 | 3 | 2.2% | 42.1% | 2.4% | 6.95 | -0.7% | 0.6% | 1.65 |
| 15m | 20.0% | 492 | 1 | 1.1% | 28.9% | -0.7% | -7.52 | -0.7% | 0.6% | 1.80 |
| 1h | 1.0% | 8 | 0 | 0.0% | 62.5% | -0.1% | -1.55 | -0.1% | -1.1% | -0.12 |
| 1d | 1.0% | 22,536 | 206 | 26.6% | 51.4% | 11.7% | 1.04 | -5.7% | 8.8% | 0.47 |

**Is the backtest better than chance?** (200 random draws per test, same number of longs and shorts per candle, same cap)

| Timeframe | Strategy return | Random stocks: median [5%, 95%] | p | Random direction: median [5%, 95%] | p |
|---|---:|---:|---:|---:|---:|
| 5m | 2.4% | -1.2% [-2.0%, -0.1%] | 0.005 | -1.5% [-2.6%, -0.2%] | 0.005 |
| 15m | -0.7% | -0.6% [-1.1%, -0.0%] | 0.657 | -0.3% [-1.2%, 0.8%] | 0.786 |
| 1h | -0.1% | 0.0% [-0.1%, 0.1%] | 0.955 | -0.0% [-0.1%, 0.1%] | 0.672 |
| 1d | 11.7% | 7.9% [6.0%, 10.0%] | 0.010 | -8.9% [-12.0%, -5.9%] | 0.005 |

p is the share of random draws that did at least as well as the strategy (smallest possible value 0.005).

**Walk-forward** (5 consecutive test blocks covering the last 50% of each timeframe's history; each fold retrains on all earlier data and re-picks threshold and cap on its own validation set; generated 2026-12-06T17:49:03)

| Timeframe | Out-of-sample period | Accuracy (mean ± sd) | Macro-F1 (mean ± sd) | Signal precision | Thresholds per fold | Return | Sharpe | Max drawdown | Buy & hold | Folds beating B&H | p (random stocks) | p (random direction) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5m | 2026-10-22 → 2026-12-04 | 39.1% ± 8.5 | 0.332 ± 0.060 | 33.8% | abstain, abstain, abstain, 0.64, 0.66 | 2.9% | 4.17 | -1.2% | 6.4% | 3/5 | 0.010 | 0.010 |
| 15m | 2026-10-22 → 2026-12-04 | 41.9% ± 13.5 | 0.321 ± 0.106 | 41.5% | abstain, 0.58, abstain, abstain, abstain | 2.9% | 3.08 | -1.5% | 6.9% | 2/5 | 0.010 | 0.010 |
| 1h | 2025-06-18 → 2026-12-04 | 52.3% ± 1.2 | 0.421 ± 0.012 | 34.1% | 0.66, 0.58, 0.64, 0.60, 0.72 | -5.1% | -0.37 | -10.8% | 13.1% | 2/5 | 0.564 | 0.109 |
| 1d | 2022-01-07 → 2026-12-03 | 38.8% ± 2.2 | 0.346 ± 0.012 | 23.1% | 0.56, 0.40, 0.44, 0.40, 0.42 | 68.7% | 0.74 | -25.8% | 180.5% | 1/5 | 0.020 | 0.010 |

| Timeframe | Walk-forward equity |
|---|---|
| 5m | ![](results/walkforward_5m.png) |
| 15m | ![](results/walkforward_15m.png) |
| 1h | ![](results/walkforward_1h.png) |
| 1d | ![](results/walkforward_1d.png) |

**Top 5 features (LightGBM gain)**

- **5m**: `tod_cos` (20.7%), `vix_level` (11.3%), `mkt_ret_1` (10.6%), `mkt_ret_6` (9.4%), `vix_chg` (9.4%)
- **15m**: `tod_cos` (18.9%), `mkt_ret_1` (12.9%), `vix_level` (12.1%), `vix_chg` (11.8%), `mkt_rsi` (11.7%)
- **1h**: `tod_sin` (24.9%), `tod_cos` (19.0%), `mkt_ret_6` (9.6%), `vix_level` (9.4%), `mkt_rsi` (8.9%)
- **1d**: `mkt_ret_1` (18.0%), `vix_level` (16.8%), `vix_chg` (15.4%), `mkt_rsi` (15.1%), `mkt_ret_6` (13.3%)

| Timeframe | Confusion matrices | Equity curve |
|---|---|---|
| 5m | ![](results/confusion_5m.png) | ![](results/equity_5m.png) |
| 15m | ![](results/confusion_15m.png) | ![](results/equity_15m.png) |
| 1h | ![](results/confusion_1h.png) | ![](results/equity_1h.png) |
| 1d | ![](results/confusion_1d.png) | ![](results/equity_1d.png) |
<!-- RESULTS_END -->

Earlier results and the methodology behind them are archived in
[`docs/RESULTS_V1.md`](docs/RESULTS_V1.md).

### Reading the results

* **Accuracy vs macro-F1.** Most candles are Neutral (the baseline's accuracy in the table is
  exactly the Neutral share of the test set), so the majority baseline already has high raw accuracy, but it never predicts Up or Down, which shows in its low
  macro-F1. LightGBM is trained with balanced class weights, so it deliberately gives up raw
  accuracy to detect Up and Down moves. Its macro-F1 is the fair comparison with the baseline.
* **Signals.** "Signal precision" is the accuracy of the Up/Down calls above the threshold,
  and "Coverage" is the share of candles that produce such a call.
* **Backtest rules.** The backtest enters at the close of the signal candle and exits one
  candle later. It skips entries on candles that closed locked at a circuit limit (an order
  there would not fill; detected approximately as a close at the high or low after a move of
  at least 4.5% on the day). At most k = 10 positions are open per candle, each with 1/10 of
  capital; unused slots stay in cash. Without a per-position limit, a candle with a single
  signal put all capital into one stock. An earlier version picked a per-position cap
  (1–20%) on validation, but the pick swung exposure between 33% and 66% across runs with
  near-identical models, so the limit is now fixed. Without the circuit rule the 1d
  backtest showed +343%, mostly from trades that could not have been filled (see
  [`docs/RESULTS_V1.md`](docs/RESULTS_V1.md) and `scripts/diagnose_backtest.py`).
* **Better than chance?** The permutation table compares the strategy with random stock
  picks and random directions under the same exposure. A low p means the model's choices
  carry information; it does not mean the strategy is profitable after costs. Random trades
  at the same frequency mostly lose to costs, so a losing strategy can still have a low p.
* **Walk-forward is the headline.** The single split scores one short test period (8–10 days
  for 5m and 15m). The walk-forward chains five out-of-sample periods, each with its own
  retrained model and policy. "abstain" means validation found no threshold that was
  robustly profitable, so that fold does not trade. No timeframe beats equal-weight buy &
  hold out of sample. 1d is profitable and beats random picks, but buy & hold is fully
  invested while the strategy is mostly in cash, long and short, holding one day. 1h shows no
  edge (p ≈ 0.56).
* **Run-to-run variation.** The same code and data on a different machine can produce a
  slightly different model, and that can move the chosen policy. The 1d walk-forward total
  was +34% locally and +69% on Colab, so treat differences of that size as noise.
* **Backtest caveats.** No slippage, market impact or shorting constraints. Treat these
  results as a research measurement, not a trading recommendation.

## 7. How to run

### Locally (macOS / Linux, Python 3.11)

```bash
./run_all.sh --quick     # ~30 stocks: setup, download, train, test, then launch the app (a few minutes)
./run_all.sh             # all Nifty 500 stocks
```

Or run the steps one at a time:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data [--quick] [--refresh]     # download + cache (skipped if the cache is under 12 h old)
python -m src.train [--quick]                # train, evaluate, save models, metrics and plots
python -m src.walkforward [--quick]          # walk-forward evaluation (5 folds, ~15-25 min full)
pytest -q                                    # leakage tests
python scripts/update_readme.py              # write the real metrics into this README
python app.py [--share]                      # dashboard at http://127.0.0.1:7860
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

Command-line predictions:

```bash
python -m src.predict --ticker RELIANCE --tf 15m
python -m src.predict --tf 1h --scan
```

### Google Colab

Open [`notebooks/Nifty500_Predictor.ipynb`](https://colab.research.google.com/github/Manan-mp/nifty500-predict/blob/main/notebooks/Nifty500_Predictor.ipynb)
in Colab and run all cells. It clones https://github.com/Manan-mp/nifty500-predict. The notebook can cache data and models on Google Drive, and the app starts
with a public `share=True` link.

### Project layout

```
config.py                 settings: timeframes, periods, thresholds, paths, seeds
src/universe.py           Nifty 500 list (download + cached copy)
src/data.py               batched yfinance download, IST conversion, parquet cache
src/features.py           raw inputs (returns, volume), market context, multi-timeframe merge, labels
src/dataset.py            time-based splits with gaps
src/models/lgbm.py        global LightGBM model
src/ensemble.py           temperature scaling and signal definition
src/backtest.py           one-candle long/short backtest vs buy & hold
src/train.py              trains and evaluates every timeframe, writes results/
src/walkforward.py        walk-forward evaluation over consecutive test blocks
src/predict.py            live predict(ticker, tf) and scan(tf)
app.py                    Gradio dashboard
scripts/update_readme.py  fills the results section above from metrics.json
scripts/diagnose_backtest.py  breaks a timeframe's backtest down by day, side and concentration
tests/test_no_leakage.py  leakage tests
tests/test_backtest.py    backtest rules (circuit locks, top k, signals, policy search)
tests/test_models.py      seed ensemble (averaging, save/load)
notebooks/                Colab notebook
run_all.sh                one-command pipeline
```

## 8. Screenshots

_Add screenshots of the three app tabs here:_

| Stock Predictor | Market Scanner | Model Performance |
|---|---|---|
| `docs/predictor.png` | `docs/scanner.png` | `docs/performance.png` |

## 9. Limitations and future work

* **Data:** Yahoo data is free but delayed, intraday history is short (60 days for 5m/15m), and
  data quality issues can slip through.
* **Live feed:** connect a broker API such as **Zerodha Kite Connect** (WebSocket ticks) for
  real-time candles and order placement.
* **News sentiment:** add headline and announcement sentiment (NSE corporate filings, news APIs)
  as features.
* **Walk-forward retraining:** retrain on a rolling window, for example weekly, and report
  walk-forward metrics instead of a single split.
* **Sequence models:** add the planned transformer over the last 64 candles and ensemble it with
  LightGBM.
* **Realistic backtest:** slippage, position sizing, capital limits and short-selling rules.

## 10. Disclaimer

This is an **educational project, not financial advice**. Past performance in a backtest does
not predict future returns. Do not trade real money based on these signals.
