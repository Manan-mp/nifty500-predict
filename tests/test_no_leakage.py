"""Leakage tests. Run with:  pytest -q

Uses synthetic random-walk candles (no network), plus the real cached data if present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.dataset import assign_split, compute_splits  # noqa: E402
from src.features import META_COLS, build_features, feature_columns, htf_close_time, htf_prefix  # noqa: E402

TICKERS = ["AAA.NS", "BBB.NS", "CCC.NS"]
SECTORS = {"Tech": 1, "Bank": 2}
TICKER_SECTOR = {"AAA.NS": "Tech", "BBB.NS": "Bank", "CCC.NS": "Tech"}


# --------------------------------------------------------------------------- synthetic data
def _session_times(tf: str, days: pd.DatetimeIndex) -> list[pd.Timestamp]:
    if tf == "1d":
        return list(days)
    step = config.TF_MINUTES[tf]
    out = []
    for d in days:
        t = d + pd.Timedelta(hours=9, minutes=15)
        end = d + pd.Timedelta(hours=15, minutes=30)
        while t < end:
            out.append(t)
            t += pd.Timedelta(minutes=step)
    return out


def _candles(ticker: str, times: list[pd.Timestamp], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(times)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))
    vol = rng.integers(1_000, 50_000, n).astype(float)
    return pd.DataFrame({"ticker": ticker, "datetime": times, "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol})


def make_data(tf: str, n_days: int = 90):
    days = pd.bdate_range("2025-01-01", periods=n_days)
    frames = {}
    for t in sorted({tf, *config.HIGHER_TF[tf]}):
        times = _session_times(t, days)
        frames[t] = pd.concat([_candles(tk, times, seed=i * 7 + len(t)) for i, tk in enumerate(TICKERS)],
                              ignore_index=True)
    ctx_times = _session_times(tf, days)
    ctx = pd.concat([_candles(config.CONTEXT_TICKERS["nifty"], ctx_times, 99),
                     _candles(config.CONTEXT_TICKERS["vix"], ctx_times, 98)], ignore_index=True)
    return frames, ctx


def build(tf: str, frames: dict, ctx: pd.DataFrame, training=True, keep_src_time=True):
    return build_features(tf, frames[tf], ctx, {h: frames[h] for h in config.HIGHER_TF[tf]},
                          SECTORS, TICKER_SECTOR, training=training, keep_src_time=keep_src_time)


# --------------------------------------------------------------------------- tests
@pytest.mark.parametrize("tf", config.TIMEFRAMES)
def test_split_dates_in_order(tf):
    frames, ctx = make_data(tf, n_days=400 if tf == "1d" else 90)
    df = build(tf, frames, ctx)
    s = compute_splits(df["datetime"])
    assert s.train_end < s.val_start <= s.val_end < s.test_start <= s.test_end
    split = assign_split(df, s)
    tr, va, te = (df.loc[split == k, "datetime"] for k in ("train", "val", "test"))
    assert tr.max() < va.min() and va.max() < te.min()
    # at least SPLIT_GAP unique timestamps separate the splits
    ts = pd.DatetimeIndex(np.sort(df["datetime"].unique()))
    pos = lambda t: int(ts.searchsorted(pd.Timestamp(t)))  # noqa: E731
    assert pos(va.min()) - pos(tr.max()) > config.SPLIT_GAP - 1
    assert pos(te.min()) - pos(va.max()) > config.SPLIT_GAP - 1


@pytest.mark.parametrize("tf", ["5m", "15m", "1h"])
def test_higher_timeframe_uses_only_closed_candles(tf):
    frames, ctx = make_data(tf)
    df = build(tf, frames, ctx)
    for h in config.HIGHER_TF[tf]:
        src = pd.to_datetime(df[htf_prefix(h) + "src_time"])
        assert src.notna().all()
        closes = htf_close_time(src, h)
        # the HTF candle that supplied the features closed at or before this row's candle START
        assert (closes <= df["datetime"]).all(), f"{h} context leaks into {tf}"


@pytest.mark.parametrize("tf", ["5m", "1h"])
def test_htf_values_match_closed_candle(tf):
    """The merged HTF r_lag0 equals the log return of the last fully closed HTF candle."""
    frames, ctx = make_data(tf)
    df = build(tf, frames, ctx)
    h = config.HIGHER_TF[tf][0]
    hraw = frames[h].sort_values(["ticker", "datetime"]).copy()
    hraw["ret_1"] = np.log(hraw["close"]).groupby(hraw["ticker"]).diff()
    look = hraw.set_index(["ticker", "datetime"])["ret_1"]
    src = pd.to_datetime(df[htf_prefix(h) + "src_time"])
    expected = look.reindex(list(zip(df["ticker"], src))).to_numpy()
    np.testing.assert_allclose(df[htf_prefix(h) + "r_lag0"].to_numpy(), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("tf", config.TIMEFRAMES)
def test_features_are_causal(tf):
    """Features at time t are identical whether or not future candles exist."""
    frames, ctx = make_data(tf, n_days=300 if tf == "1d" else 60)
    full = build(tf, frames, ctx, training=False, keep_src_time=False)
    cut = full["datetime"].sort_values().unique()[int(0.6 * full["datetime"].nunique())]
    trunc_frames = {k: v[v["datetime"] <= cut] for k, v in frames.items()}
    trunc = build(tf, trunc_frames, ctx[ctx["datetime"] <= cut], training=False, keep_src_time=False)
    feats = feature_columns(tf)
    a = full[full["datetime"] == cut].set_index("ticker")[feats].sort_index()
    b = trunc[trunc["datetime"] == cut].set_index("ticker")[feats].sort_index()
    assert len(a) == len(TICKERS) and len(b) == len(TICKERS)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("tf", config.TIMEFRAMES)
def test_labels_not_in_features(tf):
    frames, ctx = make_data(tf, n_days=300 if tf == "1d" else 60)
    df = build(tf, frames, ctx, keep_src_time=False)
    feats = feature_columns(tf)
    assert not set(feats) & {"label", "fwd_ret", "close", "datetime", "ticker"}
    assert all(c not in feats for c in META_COLS)
    # on a random walk no feature can be strongly correlated with the future return
    corr = df[feats].corrwith(df["fwd_ret"]).abs().max()
    assert corr < 0.2, f"suspicious correlation {corr:.3f} with the forward return"
    # label is consistent with the next candle
    nxt = df.groupby("ticker")["close"].shift(-1) / df["close"] - 1
    ok = nxt.notna()
    np.testing.assert_allclose(df.loc[ok, "fwd_ret"], nxt[ok], rtol=1e-6)


@pytest.mark.skipif(not (config.DATA_DIR / "raw_1h.parquet").exists(), reason="no cached real data")
def test_real_data_htf_closed():
    """Same closed-candle check on the real cached 15m data (first 20 tickers)."""
    from src.data import load_context, load_raw

    raw = load_raw("15m")
    keep = sorted(raw["ticker"].unique())[:20]
    frames = {"15m": raw[raw["ticker"].isin(keep)]}
    for h in config.HIGHER_TF["15m"]:
        r = load_raw(h)
        frames[h] = r[r["ticker"].isin(keep)]
    df = build_features("15m", frames["15m"], load_context("15m"),
                        {h: frames[h] for h in config.HIGHER_TF["15m"]}, SECTORS, {},
                        training=True, keep_src_time=True)
    for h in config.HIGHER_TF["15m"]:
        closes = htf_close_time(pd.to_datetime(df[htf_prefix(h) + "src_time"]), h)
        assert (closes <= df["datetime"]).all()
    s = compute_splits(df["datetime"])
    assert s.train_end < s.val_start < s.test_start


def test_walkforward_folds_are_ordered_with_gaps():
    from src.walkforward import fold_index, make_folds

    ts = pd.Series(pd.date_range("2020-01-01", periods=2000, freq="D"))
    folds = make_folds(ts, n_folds=5, test_frac=0.5, gap=64)
    pos = {t: i for i, t in enumerate(ts)}
    prev_test_end = None
    for f in folds:
        assert pos[f["val_start"]] - pos[f["train_end"]] == 64 + 1
        assert pos[f["test_start"]] - pos[f["val_end"]] == 64 + 1
        assert f["train_end"] < f["val_start"] <= f["val_end"] < f["test_start"] <= f["test_end"]
        if prev_test_end is not None:
            assert pos[f["test_start"]] == pos[prev_test_end] + 1     # contiguous, no overlap
        prev_test_end = f["test_end"]
        idx = fold_index(ts, f)
        assert ts[idx["train"]].max() < ts[idx["val"]].min() and ts[idx["val"]].max() < ts[idx["test"]].min()
    assert folds[-1]["test_end"] == ts.iloc[-1]
    assert pos[folds[0]["test_start"]] == 1000


def test_model_inputs_are_raw_only():
    """Core principle: no candlestick bars (open/high/low) and no precomputed indicators."""
    import config
    from src.features import feature_columns

    banned = ("rsi", "macd", "bb_", "atr", "ema", "vol_20", "volume_z", "hl_range", "open",
              "high", "low", "rel_ret")
    for tf in config.TIMEFRAMES:
        cols = feature_columns(tf)
        assert not [c for c in cols if any(b in c for b in banned)], tf
        raw = [c for c in cols if not c.startswith(("tod_", "dow_", "vix_"))]
        assert all("r_lag" in c or "dv_lag" in c for c in raw), raw


def test_raw_features_ignore_high_low():
    """Changing open/high/low must not change any model input."""
    import config
    from src.features import raw_features

    n = 40
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"close": c, "volume": rng.integers(1000, 5000, n).astype(float),
                       "open": c, "high": c * 1.01, "low": c * 0.99})
    a = raw_features(df)
    b = raw_features(df.assign(open=c * 0.9, high=c * 1.5, low=c * 0.5))
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns)[:config.RAW_RET_LAGS] == [f"r_lag{i}" for i in range(config.RAW_RET_LAGS)]
    assert np.isclose(a["r_lag1"].iloc[5], np.log(c[4] / c[3]))
