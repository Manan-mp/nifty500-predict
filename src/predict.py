"""Live signals: latest candle per stock per timeframe, built exactly as in training.

    from src.predict import predict, scan
    predict("RELIANCE", "15m")
    scan("1h", top_n=10)

Yahoo Finance data can be delayed (typically up to ~15 minutes for NSE).
"""
from __future__ import annotations

import json
import logging
import time
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from src.data import download_many
from src.ensemble import Calibrator, signals
from src.features import build_features
from src.universe import load_universe

log = logging.getLogger(__name__)
_CACHE_TTL = 300  # seconds: avoid re-downloading on every click
_cache: dict = {}

INDICATOR_LABELS = {
    "rsi_14": "RSI(14)", "macd_hist": "MACD hist / close", "bb_pctb": "Bollinger %B",
    "atr_pct": "ATR(14) %", "dist_ema20": "Distance from EMA20", "dist_ema50": "Distance from EMA50",
    "volume_z": "Volume z-score (20)", "ret_1": "Last candle return",
}


# --------------------------------------------------------------------------- models
def models_dir(quick: bool | None = None):
    """Use the full-run models if they exist, otherwise the quick ones."""
    if quick is None:
        quick = not (config.MODELS_DIR / "1d" / "meta.json").exists()
    return config.get_paths(quick)["models"]


@lru_cache(maxsize=16)
def load_model(tf: str, quick: bool | None = None):
    d = models_dir(quick) / tf
    meta = json.loads((d / "meta.json").read_text())
    booster = lgb.Booster(model_file=str(d / "lgbm.txt"))
    return booster, meta, Calibrator.from_dict(meta["calibration"])


def available_tickers(quick: bool | None = None) -> list[str]:
    for tf in config.TIMEFRAMES:
        p = models_dir(quick) / tf / "meta.json"
        if p.exists():
            return json.loads(p.read_text())["tickers"]
    return []


# --------------------------------------------------------------------------- data
def _cached_download(tickers: tuple[str, ...], tf: str) -> pd.DataFrame:
    key = (tickers, tf)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    df, failed = download_many(list(tickers), tf, period=config.LIVE_PERIODS[tf])
    if failed:
        log.warning("live download failed for %d tickers on %s", len(failed), tf)
    _cache[key] = (time.time(), df)
    return df


def drop_incomplete(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Remove the candle that is still forming (its close time is in the future)."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz=config.TZ).tz_localize(None)
    start = pd.to_datetime(df["datetime"])
    if tf == "1d":
        close = start.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    else:
        close = start + pd.Timedelta(minutes=config.TF_MINUTES[tf])
    return df[close <= now]


def live_features(tickers: list[str], tf: str, quick: bool | None = None) -> pd.DataFrame:
    """Feature rows for the latest closed candle of each ticker."""
    booster, meta, _ = load_model(tf, quick)
    uni = load_universe()
    tsec = dict(zip(uni["ticker"], uni["Industry"]))
    tickers = tuple(sorted(tickers))
    raw = drop_incomplete(_cached_download(tickers, tf), tf)
    ctx = drop_incomplete(_cached_download(tuple(config.CONTEXT_TICKERS.values()), tf), tf)
    # Higher timeframes keep their forming candle: build_features only uses HTF candles
    # shifted by one, i.e. the last *closed* one, exactly as in training.
    htf = {h: _cached_download(tickers, h) for h in config.HIGHER_TF[tf]}
    if raw.empty:
        return pd.DataFrame()
    feats = build_features(tf, raw, ctx, htf, meta["sectors"], tsec, training=False)
    return feats.groupby("ticker", sort=False).tail(1).reset_index(drop=True)


def _score(rows: pd.DataFrame, tf: str, quick: bool | None = None) -> pd.DataFrame:
    booster, meta, cal = load_model(tf, quick)
    p = cal.transform(booster.predict(rows[meta["features"] + ["sector"]]))
    out = rows[["ticker", "datetime", "close", "sector"]].copy()
    out[["p_down", "p_neutral", "p_up"]] = p
    out["prediction"] = np.array(config.CLASSES)[p.argmax(1)]
    out["confidence"] = p.max(1)
    out["signal"] = signals(p, cal.threshold)
    return out


def _norm_ticker(t: str) -> str:
    t = t.strip().upper()
    return t if t.endswith(".NS") else t + ".NS"


# --------------------------------------------------------------------------- public API
def predict(ticker: str, tf: str, quick: bool | None = None) -> dict:
    ticker = _norm_ticker(ticker)
    rows = live_features([ticker], tf, quick)
    if rows.empty:
        raise ValueError(f"No recent data for {ticker} on {tf}")
    _, meta, cal = load_model(tf, quick)
    s = _score(rows, tf, quick).iloc[0]
    r = rows.iloc[0]
    ind = {INDICATOR_LABELS[k]: float(r[k]) for k in INDICATOR_LABELS}
    ind["RSI(14)"] = (ind["RSI(14)"] + 0.5) * 100      # back to the usual 0-100 scale
    return {
        "ticker": ticker, "timeframe": tf,
        "candle_time": str(pd.Timestamp(r["datetime"])), "close": float(r["close"]),
        "prediction": s["prediction"], "signal": s["signal"],
        "confidence": float(s["confidence"]), "threshold": cal.threshold,
        "probabilities": {"Down": float(s["p_down"]), "Neutral": float(s["p_neutral"]),
                          "Up": float(s["p_up"])},
        "indicators": ind,
    }


def scan(tf: str, top_n: int = 10, quick: bool | None = None) -> dict:
    """Score every trained ticker; return the most confident Up and Down picks."""
    tickers = available_tickers(quick)
    rows = live_features(tickers, tf, quick)
    if rows.empty:
        raise ValueError("No live data returned")
    s = _score(rows, tf, quick)
    uni = load_universe().set_index("ticker")
    s["sector_name"] = s["ticker"].map(uni["Industry"]).fillna("Unknown")
    cols = ["ticker", "sector_name", "close", "p_up", "p_down", "prediction", "confidence",
            "signal", "datetime"]
    # Rank by class probability so both tables are always filled; the prediction/signal
    # columns show whether the model actually calls that stock Up/Down with confidence.
    up = s.sort_values("p_up", ascending=False).head(top_n)[cols]
    down = s.sort_values("p_down", ascending=False).head(top_n)[cols]
    return {"up": up.reset_index(drop=True), "down": down.reset_index(drop=True),
            "n_scored": int(len(s)), "latest_candle": str(s["datetime"].max()),
            "counts": s["prediction"].value_counts().to_dict()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="RELIANCE")
    ap.add_argument("--tf", default="1d")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    q = True if a.quick else None
    if a.scan:
        res = scan(a.tf, quick=q)
        print(res["up"].to_string(), "\n", res["down"].to_string(), "\n", res["counts"])
    else:
        print(json.dumps(predict(a.ticker, a.tf, quick=q), indent=2))
