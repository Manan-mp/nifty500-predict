"""Scale-free features, market context, multi-timeframe merge and labels.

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

BASE_FEATURES = (
    [f"ret_{k}" for k in config.RET_LAGS]
    + ["rsi_14", "macd_hist", "bb_pctb", "atr_pct", "vol_20", "volume_z",
       "hl_range", "dist_ema20", "dist_ema50"]
)
HTF_FEATURES = ["ret_1", "ret_3", "ret_6", "rsi_14", "macd_hist", "bb_pctb",
                "atr_pct", "vol_20", "volume_z", "dist_ema20", "dist_ema50"]
CONTEXT_FEATURES = ["mkt_ret_1", "mkt_ret_6", "mkt_rsi", "vix_level", "vix_chg", "rel_ret_1"]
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


# --------------------------------------------------------------------------- indicators
def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker technical indicators. df: one ticker sorted by datetime."""
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    lc = np.log(c)
    out = pd.DataFrame(index=df.index)
    for k in config.RET_LAGS:
        out[f"ret_{k}"] = lc.diff(k)

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    rsi = rsi.where(~(loss == 0) | gain.isna(), 100.0)
    out["rsi_14"] = rsi / 100 - 0.5

    macd = _ema(c, 12) - _ema(c, 26)
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c

    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    out["bb_pctb"] = ((c - (ma20 - 2 * sd20)) / (4 * sd20)).where(sd20 > 0, 0.5)

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c

    out["vol_20"] = out["ret_1"].rolling(20).std()
    lv = np.log1p(v.clip(lower=0))
    m, s = lv.rolling(20).mean(), lv.rolling(20).std()
    out["volume_z"] = ((lv - m) / s).where(s > 1e-9, 0.0)
    out["hl_range"] = (h - l) / c
    out["dist_ema20"] = c / _ema(c, 20) - 1
    out["dist_ema50"] = c / _ema(c, 50) - 1
    return out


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


def per_ticker_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    """Indicators for every ticker in a long frame; keeps ticker/datetime/close."""
    raw = raw.sort_values(["ticker", "datetime"]).reset_index(drop=True)
    parts = []
    for _, g in raw.groupby("ticker", sort=False):
        ind = indicators(g)
        ind["locked"] = circuit_lock(g)
        parts.append(pd.concat([g[["ticker", "datetime", "close"]], ind], axis=1))
    out = pd.concat(parts, ignore_index=True)
    num = out.columns.difference(["ticker", "datetime"])
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return out


# --------------------------------------------------------------------------- context
def market_context(context: pd.DataFrame) -> pd.DataFrame:
    """Nifty 50 return/RSI and India VIX level/change, indexed by candle start time."""
    nifty = context[context["ticker"] == config.CONTEXT_TICKERS["nifty"]]
    vix = context[context["ticker"] == config.CONTEXT_TICKERS["vix"]]
    ni = indicators(nifty.sort_values("datetime").reset_index(drop=True))
    n = pd.DataFrame({
        "datetime": nifty.sort_values("datetime")["datetime"].to_numpy(),
        "mkt_ret_1": ni["ret_1"].to_numpy(),
        "mkt_ret_6": ni["ret_6"].to_numpy(),
        "mkt_rsi": ni["rsi_14"].to_numpy(),
    })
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
    """HTF indicators shifted by ONE HTF candle per ticker (only closed candles)."""
    ind = per_ticker_indicators(htf_raw)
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
    df = per_ticker_indicators(raw)
    df = pd.concat([df, time_features(df["datetime"], tf)], axis=1)

    ctx = market_context(context)
    df = pd.merge_asof(df.sort_values("datetime"), ctx.sort_values("datetime"),
                       on="datetime", direction="backward")
    df["rel_ret_1"] = df["ret_1"] - df["mkt_ret_1"]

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
    thr = config.LABEL_ATR_MULT * df["atr_pct"]
    label = np.where(df["fwd_ret"] > thr, 2, np.where(df["fwd_ret"] < -thr, 0, 1))
    df["label"] = np.where(df["fwd_ret"].isna(), -1, label).astype("int64")

    df["sector"] = df["ticker"].map(ticker_sector).map(sectors).fillna(0).astype("int64")

    feats = feature_columns(tf)
    src_cols = [htf_prefix(h) + "src_time" for h in config.HIGHER_TF[tf]]
    df = df.dropna(subset=feats)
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
