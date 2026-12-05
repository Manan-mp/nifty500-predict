"""Nifty 500 constituents: download from NSE / Nifty Indices with a cached fallback."""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)


def _download_csv() -> pd.DataFrame | None:
    headers = {"User-Agent": config.USER_AGENT, "Accept": "text/csv,*/*"}
    for url in config.UNIVERSE_URLS:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip() for c in df.columns]
            if {"Symbol", "Industry"}.issubset(df.columns) and len(df) > 400:
                log.info("Downloaded universe from %s (%d rows)", url, len(df))
                return df
            log.warning("Unexpected CSV from %s", url)
        except Exception as e:  # noqa: BLE001
            log.warning("Universe download failed from %s: %s", url, e)
    return None


def load_universe(refresh: bool = False) -> pd.DataFrame:
    """Return DataFrame with Symbol, Industry, ticker (Yahoo symbol)."""
    path = config.UNIVERSE_CSV
    df = None
    if refresh or not path.exists():
        df = _download_csv()
        if df is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            df[["Company Name", "Industry", "Symbol"]].to_csv(path, index=False)
    if df is None:
        if not path.exists():
            raise RuntimeError("Universe download failed and no cached data/nifty500.csv")
        df = pd.read_csv(path)
    df = df[["Symbol", "Industry"] + (["Company Name"] if "Company Name" in df else [])].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Industry"] = df["Industry"].astype(str).str.strip()
    df["ticker"] = df["Symbol"] + ".NS"
    return df.drop_duplicates("ticker").reset_index(drop=True)


def quick_subset(df: pd.DataFrame, n: int = config.QUICK_N_TICKERS) -> pd.DataFrame:
    """Deterministic, sector-diverse subset: every k-th ticker of the alphabetical list."""
    step = max(1, len(df) // n)
    return df.iloc[::step].head(n).reset_index(drop=True)


def sector_map(df: pd.DataFrame) -> dict[str, int]:
    """Industry name -> integer id (0 reserved for unknown)."""
    return {s: i + 1 for i, s in enumerate(sorted(df["Industry"].unique()))}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    u = load_universe(refresh=True)
    print(u.head(), len(u), u["Industry"].nunique(), "industries")
