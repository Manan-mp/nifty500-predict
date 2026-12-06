"""Backtest rules: circuit-lock detection, locked entries skipped, per-position cap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import candle_returns, choose_policy, positions, run_backtest  # noqa: E402
from src.ensemble import selective, signals  # noqa: E402
from src.features import circuit_lock  # noqa: E402


def test_circuit_lock_daily():
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=4, freq="D"),
        "close": [100.0, 120.0, 114.0, 115.0],   # +20% at high, -5% at low, +0.9% at high
        "high":  [101.0, 120.0, 121.0, 115.0],
        "low":   [99.0, 105.0, 114.0, 113.0],
    })
    assert circuit_lock(df).tolist() == [0, 1, -1, 0]


def test_circuit_lock_uses_previous_session_close_intraday():
    t = pd.to_datetime(["2026-01-01 15:25", "2026-01-02 09:15", "2026-01-02 09:20"])
    df = pd.DataFrame({"datetime": t, "close": [100.0, 103.0, 105.0],
                       "high": [100.0, 103.0, 105.0], "low": [99.0, 101.0, 103.0]})
    # 09:15 is +3% on the day (not locked); 09:20 closes at its high +5% on the day (locked)
    assert circuit_lock(df).tolist() == [0, 0, 1]


def test_locked_entries_are_skipped():
    probs = np.array([[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0.7, 0.2, 0.1]])
    locked = np.array([1, -1, -1, 1])   # long@upper and short@lower blocked; the others not
    assert positions(probs, 0.5, locked).tolist() == [0, 0, 1, -1]


def test_confident_neutral_is_not_a_signal():
    probs = np.array([[0.1, 0.8, 0.1], [0.2, 0.3, 0.5], [0.45, 0.2, 0.35]])
    assert signals(probs, 0.4).tolist() == ["No signal", "Up", "Down"]
    acc, cov = selective(probs, np.array([1, 2, 1]), 0.4)
    assert np.isclose(cov, 2 / 3) and np.isclose(acc, 0.5)


def test_choose_policy_respects_min_trades_and_prefers_profitable():
    rng = np.random.default_rng(0)
    n_t, n_s = 60, 20
    dt = np.repeat(pd.date_range("2026-01-01", periods=n_t, freq="D"), n_s)
    fwd = rng.normal(0, 0.01, n_t * n_s)
    # confident Up calls exactly where the next return is positive -> profitable at any thr
    up = 0.40 + 0.4 * (fwd > 0)
    probs = np.c_[np.full_like(up, 0.05), 0.95 - up, up]
    meta = pd.DataFrame({"datetime": dt, "fwd_ret": fwd, "locked": 0})
    y = np.where(fwd > 0, 2, 1)
    thr, cap, table = choose_policy(meta, probs, y, "1d", thr_grid=[0.5, 0.7, 0.9],
                                    cap_grid=[0.05, 0.2], cost=0.0, min_trades=50)
    assert thr in (0.5, 0.7) and len(table) == 6
    assert next(r for r in table if r["thr"] == 0.9)["n_trades"] == 0
    # nothing qualifies -> fallback
    thr, cap, _ = choose_policy(meta, probs, y, "1d", thr_grid=[0.9], cap_grid=[0.05, 0.2],
                                min_trades=50)
    assert cap == 0.05


def test_cap_limits_weight_and_leaves_cash():
    # one candle with a single +10% trade: uncapped gets 10%, a 5% cap gets 0.5%
    r = candle_returns(np.array([0]), np.array([0.10]), 1, None)
    assert np.isclose(r[0], 0.10)
    r = candle_returns(np.array([0]), np.array([0.10]), 1, 0.05)
    assert np.isclose(r[0], 0.005)
    # many trades: 1/n is below the cap, so the cap does not bind
    r = candle_returns(np.zeros(40, dtype=int), np.full(40, 0.01), 1, 0.05)
    assert np.isclose(r[0], 0.01)


def test_run_backtest_counts_blocked():
    meta = pd.DataFrame({"ticker": ["A", "B"], "datetime": pd.to_datetime(["2026-01-01"] * 2),
                         "fwd_ret": [0.2, 0.01], "locked": [1, 0]})
    probs = np.array([[0.1, 0.2, 0.7], [0.1, 0.2, 0.7]])
    res, _ = run_backtest(meta, probs, 0.5, "1d", cost=0.0, max_weight=0.5)
    s = res["strategy"]
    assert s["n_trades"] == 1 and s["n_blocked_circuit"] == 1
    assert np.isclose(s["cumulative_return"], 0.5 * 0.01)
