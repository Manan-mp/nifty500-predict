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
    C --> D[Features<br/>returns, RSI, MACD, BB, ATR,<br/>volume z, EMA distance, time,<br/>market context, sector]
    C --> E[Higher-timeframe context<br/>1h / 1d, closed candles only]
    D --> F[Labels<br/>Up / Down / Neutral<br/>vs 0.5 × ATR%]
    E --> F
    F --> G[Time split<br/>70 / 15 / 15 with gaps]
    G --> H[Majority baseline]
    G --> I[LightGBM<br/>one global model per timeframe]
    I --> J[Temperature scaling<br/>+ confidence threshold on val]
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

All features are **scale-free** (returns, ratios, z-scores), so a ₹50 stock and a ₹50,000 stock
look alike to the model.

| Group | Features |
|---|---|
| Returns | log returns over 1, 3, 6 and 12 candles |
| Momentum and trend | RSI(14), MACD histogram / close, distance from EMA20 and EMA50 |
| Volatility | ATR(14) / close, 20-candle return volatility, (high − low) / close, Bollinger %B |
| Volume | z-score of log volume over 20 candles |
| Time | time of day (intraday) and day of week, sine/cosine encoded |
| Market context | Nifty 50 1- and 6-candle return and RSI, India VIX level and change, stock return minus Nifty return |
| Sector | industry as a LightGBM categorical feature |
| Multi-timeframe | 5m and 15m get the indicators above from **1h and 1d**; 1h gets them from **1d** |

## 4. Models

| Model | Details |
|---|---|
| **Majority baseline** | Always predicts the most common class in the training data (Neutral). It sets the bar for raw accuracy. |
| **LightGBM** | One global multiclass model per timeframe, trained on all stocks pooled. Sector is a categorical feature, classes are balanced with sample weights, and training stops early on the validation loss. Feature importance (gain) is saved. |
| **Calibration** | Temperature scaling fitted on validation, followed by a search for the confidence threshold over 0.50–0.80 on validation. The search maximises accuracy × coverage^0.25, and thresholds with under 5% coverage are ignored. |

A transformer sequence model was in the original plan but is **left out of this version** on
purpose. The project stops at the baseline and LightGBM (see Future work).

## 5. Leakage prevention

* **Time splits, never shuffled.** Unique timestamps across all stocks are split 70 / 15 / 15
  (train / val / test), with **64 empty candles between splits**. That covers the longest
  indicator look-back and the one-candle label horizon.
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
_Auto-generated by `scripts/update_readme.py` from `results/metrics.json` (full run, generated 2026-12-06T02:12:41). Training + evaluation of all timeframes took 4.0 min._

**Data used**

| Timeframe | Stocks | Train rows | Val rows | Test rows | Test period |
|---|---:|---:|---:|---:|---|
| 5m | 492 | 1,469,163 | 315,882 | 316,698 | 2026-11-23 → 2026-12-04 |
| 15m | 492 | 452,933 | 97,412 | 97,851 | 2026-11-25 → 2026-12-04 |
| 1h | 492 | 1,512,962 | 357,517 | 358,852 | 2026-07-03 → 2026-12-04 |
| 1d | 495 | 604,336 | 153,717 | 167,580 | 2025-07-11 → 2026-12-03 |

**Classification on the test set**

| Timeframe | Model | Accuracy | Macro-F1 | Accuracy when confident | Coverage (share of candles with a signal) |
|---|---|---:|---:|---:|---:|
| 5m | Majority baseline | 64.0% | 0.260 | 64.0% | 100.0% |
| 5m | LightGBM (raw) | 45.0% | 0.376 | 42.1% | 5.1% |
| 5m | LightGBM (calibrated) | 45.0% | 0.376 | 42.7% | 9.3% |
| 15m | Majority baseline | 66.2% | 0.265 | 66.2% | 100.0% |
| 15m | LightGBM (raw) | 52.5% | 0.397 | 45.5% | 6.3% |
| 15m | LightGBM (calibrated) | 52.5% | 0.397 | 57.2% | 40.3% |
| 1h | Majority baseline | 65.2% | 0.263 | 65.2% | 100.0% |
| 1h | LightGBM (raw) | 52.7% | 0.420 | 68.2% | 24.1% |
| 1h | LightGBM (calibrated) | 52.7% | 0.420 | 65.9% | 31.8% |
| 1d | Majority baseline | 61.7% | 0.254 | 61.7% | 100.0% |
| 1d | LightGBM (raw) | 36.7% | 0.335 | 31.4% | 5.6% |
| 1d | LightGBM (calibrated) | 36.7% | 0.335 | 33.0% | 8.0% |

Confidence thresholds picked on validation: 5m: 0.50, 15m: 0.50, 1h: 0.50, 1d: 0.50.

**Backtest on the test set** (long confident Up, short confident Down, hold one candle, 0.05% cost per side)

| Timeframe | Trades | Win rate | Strategy return | Strategy Sharpe | Max drawdown | Buy & hold return | Buy & hold Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5m | 22,803 | 32.7% | -23.3% | -32.89 | -24.0% | 0.6% | 1.65 |
| 15m | 15,567 | 37.7% | -7.4% | -11.51 | -8.1% | 0.6% | 1.80 |
| 1h | 39,926 | 49.1% | 8.0% | 1.23 | -11.3% | -1.1% | -0.11 |
| 1d | 11,729 | 53.2% | 342.6% | 2.99 | -23.2% | 8.8% | 0.47 |

**Top 5 features (LightGBM gain)**

- **5m**: `tod_cos` (18.0%), `mkt_ret_1` (11.5%), `vix_level` (11.1%), `mkt_ret_6` (11.0%), `mkt_rsi` (9.9%)
- **15m**: `tod_cos` (18.9%), `mkt_ret_1` (14.4%), `mkt_rsi` (11.7%), `vix_level` (11.5%), `vix_chg` (11.4%)
- **1h**: `tod_sin` (25.5%), `tod_cos` (19.5%), `mkt_rsi` (9.2%), `mkt_ret_6` (8.9%), `vix_level` (8.9%)
- **1d**: `mkt_ret_1` (18.7%), `vix_level` (17.3%), `vix_chg` (15.9%), `mkt_rsi` (15.2%), `mkt_ret_6` (12.9%)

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
* **Confident signals.** "Accuracy when confident" and "Coverage" show what happens when you
  act only on predictions above the threshold.
* **Backtest caveats.** The backtest enters at the close of the signal candle and exits one
  candle later. It has no slippage, no market impact and no shorting constraints, and it
  equal-weights all trades taken in the same candle. On days when the model fires on many
  stocks at once, the portfolio effectively becomes a market-timing bet, so a strong daily
  result can depend on a small number of days. Treat these results as a research measurement,
  not a trading recommendation.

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
src/features.py           indicators, market context, multi-timeframe merge, labels
src/dataset.py            time-based splits with gaps
src/models/lgbm.py        global LightGBM model
src/ensemble.py           temperature scaling and confidence threshold
src/backtest.py           one-candle long/short backtest vs buy & hold
src/train.py              trains and evaluates every timeframe, writes results/
src/predict.py            live predict(ticker, tf) and scan(tf)
app.py                    Gradio dashboard
scripts/update_readme.py  fills the results section above from metrics.json
tests/test_no_leakage.py  leakage tests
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
