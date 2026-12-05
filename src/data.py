"""Batched yfinance download with retries and a parquet cache.

Output per timeframe (long format, datetimes are tz-naive Asia/Kolkata candle START times):
    data/raw_{tf}.parquet      ticker, datetime, open, high, low, close, volume
    data/context_{tf}.parquet  same columns for ^NSEI and ^INDIAVIX
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime

import pandas as pd
import yfinance as yf

import config
from src.universe import load_universe, quick_subset

log = logging.getLogger(__name__)
COLS = ["ticker", "datetime", "open", "high", "low", "close", "volume"]

# yfinance keeps a sqlite tz cache; threaded downloads can hit "database is locked".
try:
    _cache = config.DATA_DIR / ".yf_cache"
    _cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(_cache))
except Exception:  # noqa: BLE001
    pass


def clean_frame(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Convert to IST, keep the trading session for intraday, drop bad rows."""
    if df.empty:
        return df
    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(config.TZ)
    else:
        dt = dt.dt.tz_convert(config.TZ)
    df = df.assign(datetime=dt.dt.tz_localize(None))
    if tf in config.INTRADAY:
        t = df["datetime"].dt.strftime("%H:%M")
        df = df[(t >= config.SESSION_START) & (t < config.SESSION_END)]
    else:
        df = df.assign(datetime=df["datetime"].dt.normalize())
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
    df["volume"] = df["volume"].fillna(0).astype("float64")
    df = df.drop_duplicates(["ticker", "datetime"], keep="last")
    return df.sort_values(["ticker", "datetime"]).reset_index(drop=True)


def _to_long(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    frames = []
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLS)
    multi = isinstance(raw.columns, pd.MultiIndex)
    for t in tickers:
        if multi:
            if t not in raw.columns.get_level_values(0):
                continue
            sub = raw[t]
        else:
            sub = raw
        sub = sub.rename(columns=str.lower)
        if "close" not in sub or sub["close"].dropna().empty:
            continue
        sub = sub[["open", "high", "low", "close", "volume"]].copy()
        sub.index.name = "datetime"
        sub = sub.reset_index()
        sub.insert(0, "ticker", t)
        frames.append(sub.dropna(subset=["close"]))
    if not frames:
        return pd.DataFrame(columns=COLS)
    return pd.concat(frames, ignore_index=True)[COLS]


def download_batch(tickers: list[str], tf: str, period: str) -> tuple[pd.DataFrame, list[str]]:
    """Download one batch; retry the tickers that came back empty with backoff."""
    remaining = list(tickers)
    got = []
    for attempt in range(config.DOWNLOAD_RETRIES):
        if not remaining:
            break
        try:
            raw = yf.download(
                remaining, period=period, interval=tf, group_by="ticker",
                auto_adjust=True, threads=True, progress=False,
            )
            long = _to_long(raw, remaining)
        except Exception as e:  # noqa: BLE001
            log.warning("batch download error (attempt %d): %s", attempt + 1, e)
            long = pd.DataFrame(columns=COLS)
        if not long.empty:
            got.append(long)
            remaining = [t for t in remaining if t not in set(long["ticker"])]
        if remaining:
            time.sleep(2 ** attempt)
    df = pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=COLS)
    return clean_frame(df, tf), remaining


def download_many(tickers: list[str], tf: str, period: str | None = None,
                  batch_size: int = config.BATCH_SIZE_DOWNLOAD) -> tuple[pd.DataFrame, list[str]]:
    period = period or config.PERIODS[tf]
    frames, failed = [], []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        df, bad = download_batch(batch, tf, period)
        frames.append(df)
        failed += bad
        log.info("  %s batch %d/%d: %d tickers ok, %d failed", tf, i // batch_size + 1,
                 (len(tickers) + batch_size - 1) // batch_size, df["ticker"].nunique(), len(bad))
    frames = [f for f in frames if not f.empty]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
    return out, failed


def _fresh(path) -> bool:
    if not path.exists():
        return False
    age_h = (time.time() - path.stat().st_mtime) / 3600
    return age_h < config.CACHE_MAX_AGE_HOURS


def download_all(quick: bool = False, refresh: bool = False, timeframes=None) -> None:
    paths = config.get_paths(quick)
    uni = load_universe()
    if quick:
        uni = quick_subset(uni)
    tickers = uni["ticker"].tolist()
    report = {}
    for tf in timeframes or config.TIMEFRAMES:
        raw_p = paths["data"] / f"raw_{tf}.parquet"
        ctx_p = paths["data"] / f"context_{tf}.parquet"
        if not refresh and _fresh(raw_p) and _fresh(ctx_p):
            log.info("%s: cache is fresh, skipping (use --refresh to force)", tf)
            continue
        t0 = time.time()
        log.info("%s: downloading %d tickers, period=%s", tf, len(tickers), config.PERIODS[tf])
        df, failed = download_many(tickers, tf)
        for fp in config.FALLBACK_PERIODS.get(tf, []):
            if not failed:
                break
            log.info("%s: retrying %d failed tickers with period=%s", tf, len(failed), fp)
            extra, failed = download_many(failed, tf, period=fp)
            df = pd.concat([df, extra], ignore_index=True)
        counts = df.groupby("ticker").size()
        short = counts[counts < config.MIN_ROWS[tf]].index.tolist()
        df = df[~df["ticker"].isin(short)].reset_index(drop=True)
        ctx, ctx_failed = download_many(list(config.CONTEXT_TICKERS.values()), tf)
        if ctx_failed:
            log.warning("%s: context download failed for %s", tf, ctx_failed)
        df.to_parquet(raw_p, index=False)
        ctx.to_parquet(ctx_p, index=False)
        report[tf] = {
            "tickers_ok": int(df["ticker"].nunique()), "rows": int(len(df)),
            "failed": failed, "too_short": short, "context_failed": ctx_failed,
            "start": str(df["datetime"].min()), "end": str(df["datetime"].max()),
            "seconds": round(time.time() - t0, 1),
        }
        log.info("%s: saved %d rows for %d tickers (%d failed, %d too short) in %.0fs",
                 tf, len(df), df["ticker"].nunique(), len(failed), len(short), time.time() - t0)
    if report:
        rp = paths["data"] / "download_report.json"
        old = json.loads(rp.read_text()) if rp.exists() else {}
        old.update(report)
        old["updated_at"] = datetime.now().isoformat(timespec="seconds")
        rp.write_text(json.dumps(old, indent=2))


def load_raw(tf: str, quick: bool = False) -> pd.DataFrame:
    return pd.read_parquet(config.get_paths(quick)["data"] / f"raw_{tf}.parquet")


def load_context(tf: str, quick: bool = False) -> pd.DataFrame:
    return pd.read_parquet(config.get_paths(quick)["data"] / f"context_{tf}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download Nifty 500 OHLCV from Yahoo Finance")
    ap.add_argument("--quick", action="store_true", help="~30 tickers only")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache")
    ap.add_argument("--tf", nargs="*", default=None, help="timeframes (default: all)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    download_all(quick=a.quick, refresh=a.refresh, timeframes=a.tf)
