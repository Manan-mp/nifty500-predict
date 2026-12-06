"""Backtest rules: circuit-lock detection, locked entries skipped, per-position cap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import candle_returns, choose_policy, keep_top_k, positions, run_backtest  # noqa: E402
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
                                    top_k=20, cost=0.0, min_trades=50)
    assert thr in (0.5, 0.7) and len(table) == 3 and cap == 0.05
    assert next(r for r in table if r["thr"] == 0.9)["n_trades"] == 0
    # nothing qualifies -> abstain (no signals), smallest cap
    thr, cap, _ = choose_policy(meta, probs, y, "1d", thr_grid=[0.9], top_k=20, min_trades=50)
    assert thr > 1 and cap == 0.05
    assert positions(probs, thr).sum() == 0


def _policy_case(n_t=90, n_s=20, seed=1):
    rng = np.random.default_rng(seed)
    dt = np.repeat(pd.date_range("2026-01-01", periods=n_t, freq="D"), n_s)
    fwd = rng.normal(0, 0.01, n_t * n_s)
    return dt, fwd, pd.DataFrame({"datetime": dt, "fwd_ret": fwd, "locked": 0})


def test_choose_policy_abstains_when_every_pair_loses():
    _, fwd, meta = _policy_case()
    # confident Up exactly where the next return is negative -> every threshold loses
    up = 0.40 + 0.4 * (fwd < 0)
    probs = np.c_[np.full_like(up, 0.05), 0.95 - up, up]
    thr, _, table = choose_policy(meta, probs, np.ones(len(fwd), int), "1d",
                                  thr_grid=[0.5, 0.6, 0.7], top_k=20, cost=0.0, min_trades=10)
    assert thr > 1 and not any(r["eligible"] for r in table)


def test_choose_policy_requires_most_subperiods_positive():
    dt, fwd, meta = _policy_case()
    # perfect calls only in the first third of validation, wrong calls afterwards, scaled so
    # the full-period Sharpe is still positive: one good block out of three is not enough
    first = dt < dt[len(dt) // 3]
    fwd = np.where(first, np.abs(fwd) * 5, -np.abs(fwd))
    meta["fwd_ret"] = fwd
    probs = np.tile([0.05, 0.15, 0.80], (len(fwd), 1))
    thr, _, table = choose_policy(meta, probs, np.full(len(fwd), 2), "1d", thr_grid=[0.5],
                                  top_k=20, cost=0.0, min_trades=10, smooth=0)
    assert table[0]["sharpe"] > 0 and sum(s > 0 for s in table[0]["sub_sharpe"]) == 1
    assert thr > 1


def test_choose_policy_smoothing_skips_isolated_spike():
    # Sharpe by threshold (one cap): an isolated spike at 0.6 vs a broad plateau at 0.8-0.9.
    # Built from synthetic per-threshold signals: the model is right on a share of trades
    # that depends on the threshold.
    rng = np.random.default_rng(3)
    n_t, n_s = 120, 30
    dt = np.repeat(pd.date_range("2026-01-01", periods=n_t, freq="D"), n_s)
    n = n_t * n_s
    fwd = np.abs(rng.normal(0, 0.01, n))           # all positive: every long wins
    conf = rng.choice([0.55, 0.61, 0.65, 0.75, 0.85, 0.95], size=n)
    # make trades in the 0.61 bucket and in [0.65, 0.75) lose
    loses = (conf == 0.65) | (conf == 0.75)
    fwd = np.where(loses, -fwd * 3, fwd)
    probs = np.c_[np.full(n, 0.02), 0.98 - conf, conf]
    meta = pd.DataFrame({"datetime": dt, "fwd_ret": fwd, "locked": 0})
    grid = [0.5, 0.6, 0.7, 0.8, 0.9]
    kw = dict(thr_grid=grid, top_k=20, cost=0.0, min_trades=10)
    y = np.full(n, 2)
    thr, _, table = choose_policy(meta, probs, y, "1d", smooth=1, **kw)
    sh = [r["sharpe"] for r in table]
    # score = mean Sharpe of the threshold and its neighbours (truncated at the grid edges)
    for i, r in enumerate(table):
        assert np.isclose(r["score"], np.mean(sh[max(0, i - 1):i + 2]))
        assert len(r["sub_sharpe"]) == 3
    # the smoothed pick is the best eligible neighbourhood, on the 0.8-0.9 plateau
    assert thr == max((r for r in table if r["eligible"]), key=lambda r: r["score"])["thr"]
    assert thr in (0.8, 0.9)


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
    res, _ = run_backtest(meta, probs, 0.5, "1d", cost=0.0, top_k=2)
    s = res["strategy"]
    assert s["n_trades"] == 1 and s["n_blocked_circuit"] == 1
    assert np.isclose(s["cumulative_return"], 0.5 * 0.01)


def test_buy_hold_matched_scales_by_exposure():
    meta = pd.DataFrame({"ticker": list("ABCD") * 2,
                         "datetime": pd.to_datetime(["2026-01-01"] * 4 + ["2026-01-02"] * 4),
                         "fwd_ret": [0.01, 0.02, 0.03, 0.04, -0.01, 0.0, 0.01, 0.02], "locked": 0})
    probs = np.tile([0.1, 0.2, 0.7], (8, 1))
    probs[4:] = [0.1, 0.8, 0.1]                     # second candle: no signals
    res, _ = run_backtest(meta, probs, 0.5, "1d", cost=0.0, top_k=10)
    # candle 1: 4 trades x 10% = 40% exposure, candle 2: 0% -> average 20%
    assert np.isclose(res["strategy"]["avg_exposure"], 0.2)
    bh = (1 + 0.025) * (1 + 0.005) - 1
    bhm = (1 + 0.2 * 0.025) * (1 + 0.2 * 0.005) - 1
    assert np.isclose(res["buy_hold"]["cumulative_return"], bh)
    assert np.isclose(res["buy_hold_matched"]["cumulative_return"], bhm)


def test_top_k_keeps_most_confident_per_candle():
    # candle 0: four calls; candle 1: one call
    probs = np.array([[0.1, 0.2, 0.70], [0.6, 0.3, 0.1], [0.1, 0.1, 0.80], [0.05, 0.05, 0.90],
                      [0.1, 0.2, 0.7]])
    t = np.array([0, 0, 0, 0, 1])
    pos = positions(probs, 0.5, None, t, top_k=2)
    assert pos.tolist() == [0, 0, 1, 1, 1]          # 0.90 and 0.80 kept, 0.70 and 0.60 dropped
    assert keep_top_k(np.array([1, -1, 1]), np.array([0.6, 0.9, 0.7]), np.zeros(3, int), 5).tolist() == [1, -1, 1]


def test_top_k_skips_locked_before_ranking():
    # the most confident call is locked, so the next one takes its slot
    probs = np.array([[0.05, 0.05, 0.90], [0.1, 0.2, 0.7], [0.1, 0.3, 0.6]])
    pos = positions(probs, 0.5, np.array([1, 0, 0]), np.zeros(3, int), top_k=1)
    assert pos.tolist() == [0, 1, 0]


def test_run_backtest_top_k_weights_and_cash():
    # 3 qualifying calls, k = 2: the two most confident trade with 1/2 each
    meta = pd.DataFrame({"ticker": list("ABC"), "datetime": pd.to_datetime(["2026-01-01"] * 3),
                         "fwd_ret": [0.02, 0.04, 0.10], "locked": 0})
    probs = np.array([[0.1, 0.1, 0.8], [0.1, 0.2, 0.7], [0.1, 0.3, 0.6]])
    res, _ = run_backtest(meta, probs, 0.5, "1d", cost=0.0, top_k=2)
    assert res["strategy"]["n_trades"] == 2 and res["strategy"]["n_signals"] == 3
    assert np.isclose(res["strategy"]["cumulative_return"], 0.5 * 0.02 + 0.5 * 0.04)
    # k = 10: one trade only uses 10% of capital
    res, _ = run_backtest(meta.iloc[:1], probs[:1], 0.5, "1d", cost=0.0, top_k=10)
    assert np.isclose(res["strategy"]["cumulative_return"], 0.1 * 0.02)
    assert np.isclose(res["strategy"]["avg_exposure"], 0.1)
