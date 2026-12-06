"""Raw-input features, market context, multi-timeframe merge and labels.

Core principle: the model never sees candlestick bars (open/high/low) or precomputed
indicators. Its inputs are only close-to-close returns and volume changes of past candles
(each lag separately, so the model finds its own patterns), the same for Nifty 50 and India
VIX, time of day / week, and sector. High/low are used outside the model only: for the
label's volatility band (ATR) and for circuit-lock detection in the backtest.

Timestamps are candle START times (IST, tz-naive). A row's features use that candle's
close, so they are known when the candle closes. The label is the direction of the
NEXT candle.

Higher-timeframe (HTF) context: HTF features are shifted by one HTF candle and merged
backward on start time. A lower-TF row starting at t therefore only sees the HTF candle
*before* the one that contains t, which closed at or before t. No lookahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

# r_lag{i}: log close return of the candle i steps back (lag0 = the latest closed candle)
# dv_lag{i}: change in log(1 + volume) of the candle i steps back
BASE_FEATURES = ([f"r_lag{i}" for i in range(config.RAW_RET_LAGS)]
                 + [f"dv_lag{i}" for i in range(config.RAW_VOL_LAGS)])
HTF_FEATURES = [f"r_lag{i}" for i in range(config.RAW_HTF_LAGS)] + ["dv_lag0"]
CONTEXT_FEATURES = [f"mkt_r_lag{i}" for i in range(config.RAW_MKT_LAGS)] + ["vix_level", "vix_chg"]
# `locked` (+1 upper circuit, -1 lower circuit, 0 free) is for the backtest only, never a feature.
META_COLS = ["ticker", "datetime", "sector", "close", "fwd_ret", "label", "locked"]


def htf_prefix(htf: str) -> str:
    return f"htf{htf}_"


def feature_columns(tf: str) -> list[str]:
    cols = list(BASE_FEATURES)
    if tf in config.INTRADAY:
        cols += ["tod_sin", "tod_cos"]
    cols += ["dow_sin", "dow_cos"]
    cols += CONTEXT_FEATURES
    for h in config.HIGHER_TF[tf]:
        cols += [htf_prefix(h) + c for c in HTF_FEATURES]
    return cols


# --------------------------------------------------------------------------- raw inputs
def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker model inputs from close and volume only. df: one ticker sorted by datetime."""
    r = np.log(df["close"]).diff()
    dv = np.log1p(df["volume"].clip(lower=0)).diff()
    out = pd.DataFrame(index=df.index)
    for i in range(config.RAW_RET_LAGS):
        out[f"r_lag{i}"] = r.shift(i)
    for i in range(config.RAW_VOL_LAGS):
        out[f"dv_lag{i}"] = dv.shift(i)
    return out


def label_atr_pct(df: pd.DataFrame) -> pd.Series:
    """ATR(14) / close: sets the label's Neutral band. NOT a model input."""
    c, h, l = df["close"], df["high"], df["low"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c


def time_features(dt: pd.Series, tf: str) -> pd.DataFrame:
    out = pd.DataFrame(index=dt.index)
    if tf in config.INTRADAY:
        minutes = dt.dt.hour * 60 + dt.dt.minute - (9 * 60 + 15)
        out["tod_sin"] = np.sin(2 * np.pi * minutes / 375)
        out["tod_cos"] = np.cos(2 * np.pi * minutes / 375)
    dow = dt.dt.day_of_week
    out["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    return out


def circuit_lock(df: pd.DataFrame) -> pd.Series:
    """+1 if the candle closed locked at an upper circuit, -1 at a lower one, else 0.

    Approximation of NSE price bands: the candle closes at its high (low) and the stock is
    up (down) at least LOCK_MIN_DAY_MOVE from the previous session's close. An order at
    that close would usually not fill, so the backtest skips such entries.
    df: one ticker sorted by datetime.
    """
    c, h, l = df["close"], df["high"], df["low"]
    day = pd.to_datetime(df["datetime"]).dt.normalize()
    prev_close = day.map(c.groupby(day).last().shift(1))
    move = c / prev_close - 1
    tol = 1 - 1e-4
    up = (c >= h * tol) & (move >= config.LOCK_MIN_DAY_MOVE)
    dn = (c * tol <= l) & (move <= -config.LOCK_MIN_DAY_MOVE)
    return pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=df.index, dtype="int8")


def per_ticker_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw inputs for every ticker in a long frame, plus label/backtest helpers
    (_atr_pct, locked) that are never model inputs. Keeps ticker/datetime/close."""
    raw = raw.sort_values(["ticker", "datetime"]).reset_index(drop=True)
    parts = []
    for _, g in raw.groupby("ticker", sort=False):
        ind = raw_features(g)
        ind["_atr_pct"] = label_atr_pct(g)
        ind["locked"] = circuit_lock(g)
        parts.append(pd.concat([g[["ticker", "datetime", "close"]], ind], axis=1))
    out = pd.concat(parts, ignore_index=True)
    num = out.columns.difference(["ticker", "datetime"])
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return out


# --------------------------------------------------------------------------- context
def market_context(context: pd.DataFrame) -> pd.DataFrame:
    """Nifty 50 one-candle returns (lags) and India VIX close level/change, by candle start."""
    nifty = context[context["ticker"] == config.CONTEXT_TICKERS["nifty"]].sort_values("datetime")
    vix = context[context["ticker"] == config.CONTEXT_TICKERS["vix"]]
    r = np.log(nifty["close"].reset_index(drop=True)).diff()
    n = pd.DataFrame({"datetime": nifty["datetime"].to_numpy()})
    for i in range(config.RAW_MKT_LAGS):
        n[f"mkt_r_lag{i}"] = r.shift(i).to_numpy()
    v = vix.sort_values("datetime")
    vv = pd.DataFrame({
        "datetime": v["datetime"].to_numpy(),
        "vix_level": (v["close"] / 100).to_numpy(),
        "vix_chg": np.log(v["close"]).diff().to_numpy(),
    })
    ctx = pd.merge_asof(n.sort_values("datetime"), vv.sort_values("datetime"),
                        on="datetime", direction="backward")
    return ctx.replace([np.inf, -np.inf], np.nan)


def htf_context(htf_raw: pd.DataFrame, htf: str) -> pd.DataFrame:
    """HTF raw inputs shifted by ONE HTF candle per ticker (only closed candles)."""
    ind = per_ticker_features(htf_raw)
    keep = ["ticker", "datetime"] + HTF_FEATURES
    ind = ind[keep].copy()
    g = ind.groupby("ticker", sort=False)
    shifted = g[HTF_FEATURES].shift(1)
    src_time = g["datetime"].shift(1)       # start time of the candle the features came from
    p = htf_prefix(htf)
    out = pd.DataFrame({"ticker": ind["ticker"], "datetime": ind["datetime"]})
    out[[p + c for c in HTF_FEATURES]] = shifted.to_numpy()
    out[p + "src_time"] = src_time
    return out


def htf_close_time(src_start: pd.Series, htf: str) -> pd.Series:
    """Close time of an HTF candle given its start time (session end for daily / last bar)."""
    if htf == "1d":
        return src_start.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    end = src_start + pd.Timedelta(minutes=config.TF_MINUTES[htf])
    session_end = src_start.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    return end.where(end <= session_end, session_end)


# --------------------------------------------------------------------------- main builder
def _ns(df: pd.DataFrame) -> pd.DataFrame:
    """Unify datetime resolution (parquet/yfinance may give ms or us)."""
    return df.assign(datetime=pd.to_datetime(df["datetime"]).astype("datetime64[ns]"))


def build_features(
    tf: str,
    raw: pd.DataFrame,
    context: pd.DataFrame,
    htf_raw: dict[str, pd.DataFrame],
    sectors: dict[str, int],
    ticker_sector: dict[str, str],
    training: bool = True,
    keep_src_time: bool = False,
) -> pd.DataFrame:
    """Return one long frame: META_COLS + feature_columns(tf), sorted by ticker, datetime.

    training=True drops rows without a label (the last candle of each ticker).
    training=False keeps the latest candle so it can be predicted live.
    """
    raw, context = _ns(raw), _ns(context)
    htf_raw = {h: _ns(v) for h, v in htf_raw.items()}
    df = per_ticker_features(raw)
    df = pd.concat([df, time_features(df["datetime"], tf)], axis=1)

    ctx = market_context(context)
    df = pd.merge_asof(df.sort_values("datetime"), ctx.sort_values("datetime"),
                       on="datetime", direction="backward")

    for h in config.HIGHER_TF[tf]:
        hc = htf_context(htf_raw[h], h).sort_values("datetime")
        hc = hc.rename(columns={"datetime": "_htf_dt"})
        df = pd.merge_asof(df.sort_values("datetime"), hc, left_on="datetime",
                           right_on="_htf_dt", by="ticker", direction="backward")
        df = df.drop(columns="_htf_dt")

    df = df.sort_values(["ticker", "datetime"]).reset_index(drop=True)

    # label: direction of the next candle relative to 0.5 * ATR%
    nxt = df.groupby("ticker", sort=False)["close"].shift(-1)
    df["fwd_ret"] = nxt / df["close"] - 1
    thr = config.LABEL_ATR_MULT * df["_atr_pct"]
    label = np.where(df["fwd_ret"] > thr, 2, np.where(df["fwd_ret"] < -thr, 0, 1))
    df["label"] = np.where(df["fwd_ret"].isna(), -1, label).astype("int64")

    df["sector"] = df["ticker"].map(ticker_sector).map(sectors).fillna(0).astype("int64")

    feats = feature_columns(tf)
    src_cols = [htf_prefix(h) + "src_time" for h in config.HIGHER_TF[tf]]
    df = df.dropna(subset=feats + ["_atr_pct"])
    if training:
        df = df[df["label"] >= 0]
    cols = META_COLS + feats + (src_cols if keep_src_time else [])
    out = df[cols].reset_index(drop=True)
    out[feats] = out[feats].astype("float32")
    return out


def build_from_cache(tf: str, quick: bool, universe: pd.DataFrame, sectors: dict[str, int],
                     keep_src_time: bool = False) -> pd.DataFrame:
    from src.data import load_context, load_raw

    raw = load_raw(tf, quick)
    htf = {h: load_raw(h, quick) for h in config.HIGHER_TF[tf]}
    tsec = dict(zip(universe["ticker"], universe["Industry"]))
    return build_features(tf, raw, load_context(tf, quick), htf, sectors, tsec,
                          training=True, keep_src_time=keep_src_time)
