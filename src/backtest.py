"""One-candle long/short backtest versus equal-weight buy-and-hold.

Rules:
* Long confident Up, short confident Down, hold one candle, pay `cost` per side.
* Skip entries on circuit-locked candles (a long at an upper-circuit close, a short at a
  lower-circuit close would not fill).
* Each trade gets min(1/n, max_weight) of capital, n = trades in that candle; the rest is
  cash. max_weight and the confidence threshold are chosen together on validation
  (choose_policy: smoothed Sharpe after costs, must hold on most validation sub-periods,
  otherwise the model abstains).
* Permutation tests compare the result with random stock picks and random directions that
  keep the same per-candle exposure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.ensemble import signal_mask


def _stats(r: pd.Series, periods_per_year: int) -> dict:
    eq = (1 + r).cumprod()
    sd = r.std()
    dd = (eq / eq.cummax() - 1).min() if len(eq) else 0.0
    return {
        "cumulative_return": float(eq.iloc[-1] - 1) if len(eq) else 0.0,
        "sharpe": float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0,
        "max_drawdown": float(dd),
    }


def positions(probs: np.ndarray, threshold: float, locked: np.ndarray | None = None) -> np.ndarray:
    """+1 long / -1 short / 0 flat, with circuit-locked entries removed."""
    pred = probs.argmax(1)
    sig = signal_mask(probs, threshold)
    pos = np.where(sig & (pred == 2), 1, np.where(sig & (pred == 0), -1, 0))
    if locked is not None:
        pos = np.where(pos * locked == 1, 0, pos)   # long & upper lock, or short & lower lock
    return pos


def candle_returns(t_idx: np.ndarray, net: np.ndarray, n_times: int, max_weight: float | None) -> np.ndarray:
    """Portfolio return per candle: each trade weighted min(1/n, max_weight)."""
    n = np.bincount(t_idx, minlength=n_times)
    w = 1.0 / np.maximum(n, 1)
    if max_weight is not None:
        w = np.minimum(w, max_weight)
    return np.bincount(t_idx, weights=net, minlength=n_times) * w


def run_backtest(meta: pd.DataFrame, probs: np.ndarray, threshold: float, tf: str,
                 cost: float = config.COST_PER_SIDE, max_weight: float | None = None,
                 perm_draws: int = 0, keep_draws: bool = False) -> tuple[dict, pd.DataFrame]:
    """meta: rows with ticker, datetime, fwd_ret, locked. probs: calibrated probabilities."""
    locked = meta["locked"].to_numpy() if "locked" in meta else None
    raw_pos = positions(probs, threshold)
    pos = positions(probs, threshold, locked)
    fwd = meta["fwd_ret"].to_numpy()
    times, t_all = np.unique(meta["datetime"].to_numpy(), return_inverse=True)
    m = pos != 0
    net = pos[m] * fwd[m] - 2 * cost
    strat = pd.Series(candle_returns(t_all[m], net, len(times), max_weight), index=times)
    bh = pd.Series(np.bincount(t_all, weights=fwd, minlength=len(times))
                   / np.bincount(t_all, minlength=len(times)), index=times)
    n = np.bincount(t_all[m], minlength=len(times))
    exposure = np.minimum(n * (max_weight or 1.0), 1.0) if max_weight else (n > 0).astype(float)
    ppy = config.PERIODS_PER_YEAR[tf]
    res = {
        "strategy": {
            **_stats(strat, ppy),
            "n_trades": int(m.sum()),
            "n_long": int((pos == 1).sum()),
            "n_short": int((pos == -1).sum()),
            "n_blocked_circuit": int(((raw_pos != 0) & (pos == 0)).sum()),
            "win_rate": float((net > 0).mean()) if m.any() else float("nan"),
            "avg_trade_net": float(net.mean()) if m.any() else float("nan"),
            "avg_exposure": float(exposure.mean()),
        },
        "buy_hold": _stats(bh, ppy),
        # buy & hold scaled down to the strategy's average share of capital in use
        "buy_hold_matched": _stats(bh * exposure.mean(), ppy),
        "cost_per_side": cost,
        "threshold": threshold,
        "max_weight": max_weight,
    }
    if perm_draws:
        res["permutation"] = permutation_test(fwd, locked, t_all, pos, len(times), cost,
                                              max_weight, perm_draws, res["strategy"]["cumulative_return"],
                                              keep_draws)
    curve = pd.DataFrame({"datetime": times, "strategy": (1 + strat.to_numpy()).cumprod(),
                          "buy_hold": (1 + bh.to_numpy()).cumprod()})
    return res, curve


def _sharpe(r: np.ndarray, ppy: int) -> float:
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0


def choose_policy(meta: pd.DataFrame, probs: np.ndarray, y: np.ndarray, tf: str,
                  thr_grid: list[float] = config.CONF_GRID,
                  cap_grid: list[float] = config.MAX_WEIGHT_GRID,
                  cost: float = config.COST_PER_SIDE,
                  min_trades: int = config.MIN_VAL_TRADES,
                  smooth: int = config.POLICY_SMOOTH,
                  n_sub: int = config.POLICY_SUBPERIODS,
                  min_pos_sub: int = config.POLICY_MIN_POSITIVE_SUB) -> tuple[float, float, list[dict]]:
    """Pick (confidence threshold, position cap) on validation, robustly.

    For every pair the backtest Sharpe after costs is computed on the whole validation set and
    on `n_sub` consecutive blocks of it. A pair is eligible if it has >= `min_trades` trades,
    positive Sharpe in >= `min_pos_sub` blocks, and a positive score, where the score is the
    mean full-val Sharpe over thresholds within +-`smooth` grid steps (same cap). Smoothing
    keeps the pick off isolated lucky cells. The eligible pair with the best score wins (ties:
    higher threshold, then smaller cap). If none is eligible the model abstains:
    (NO_TRADE_THR, smallest cap), which produces no signals.
    Returns (threshold, cap, table) where table has one row per pair.
    """
    locked = meta["locked"].to_numpy() if "locked" in meta else None
    fwd = meta["fwd_ret"].to_numpy()
    times, t_all = np.unique(meta["datetime"].to_numpy(), return_inverse=True)
    blocks = np.array_split(np.arange(len(times)), n_sub)
    ppy = config.PERIODS_PER_YEAR[tf]
    rows = []
    for thr in thr_grid:
        pos = positions(probs, thr, locked)
        m = pos != 0
        n_tr = int(m.sum())
        net = pos[m] * fwd[m] - 2 * cost
        prec = float((probs[m].argmax(1) == y[m]).mean()) if n_tr else float("nan")
        for cap in cap_grid:
            r = candle_returns(t_all[m], net, len(times), cap) if n_tr else np.zeros(len(times))
            rows.append({"thr": float(thr), "max_weight": float(cap), "n_trades": n_tr,
                         "precision": prec, "coverage": n_tr / len(fwd),
                         "sharpe": _sharpe(r, ppy),
                         "sub_sharpe": [_sharpe(r[b], ppy) for b in blocks],
                         "cumulative_return": float(np.prod(1 + r) - 1)})
    # smoothed score along the threshold axis, separately per cap
    n_thr, n_cap = len(thr_grid), len(cap_grid)
    sh = np.array([r["sharpe"] for r in rows]).reshape(n_thr, n_cap)
    for i in range(n_thr):
        lo, hi = max(0, i - smooth), min(n_thr, i + smooth + 1)
        for j in range(n_cap):
            row = rows[i * n_cap + j]
            row["score"] = float(sh[lo:hi, j].mean())
            row["eligible"] = bool(row["n_trades"] >= min_trades and row["score"] > 0
                                   and sum(s > 0 for s in row["sub_sharpe"]) >= min_pos_sub)
    ok = [r for r in rows if r["eligible"]]
    if not ok:
        return float(config.NO_TRADE_THR), float(min(cap_grid)), rows
    best = max(ok, key=lambda d: (round(d["score"], 6), d["thr"], -d["max_weight"]))
    return best["thr"], best["max_weight"], rows


def permutation_test(fwd: np.ndarray, locked: np.ndarray | None, t_all: np.ndarray, pos: np.ndarray,
                     n_times: int, cost: float, max_weight: float | None, draws: int,
                     actual: float, keep_draws: bool = False) -> dict:
    """Null distributions of the cumulative return with the same per-candle exposure.

    random_stocks: each candle keeps its number of longs and shorts, on random stocks that
                   are not circuit-locked in the trade's direction.
    random_sign:   the model's selected trades, each with a random direction.
    """
    rng = np.random.default_rng(config.SEED)
    lk = np.zeros_like(fwd, dtype=int) if locked is None else locked
    order = np.argsort(t_all, kind="stable")
    bounds = np.searchsorted(t_all[order], np.arange(n_times + 1))
    m = pos != 0
    n_long = np.bincount(t_all[pos == 1], minlength=n_times)
    n_short = np.bincount(t_all[pos == -1], minlength=n_times)
    active = np.where(n_long + n_short > 0)[0]
    tr_t, tr_r = t_all[m], fwd[m]

    def cum(ret: np.ndarray) -> float:
        return float(np.prod(1 + ret) - 1)

    rs, sg = [], []
    for _ in range(draws if m.any() else 0):
        ts, nets = [], []
        for t in active:
            rows = order[bounds[t]:bounds[t + 1]]
            for side, k in ((1, n_long[t]), (-1, n_short[t])):
                if not k:
                    continue
                ok = rows[lk[rows] != side]
                pick = rng.choice(ok, size=min(k, len(ok)), replace=False)
                ts.append(np.full(len(pick), t))
                nets.append(side * fwd[pick] - 2 * cost)
        rs.append(cum(candle_returns(np.concatenate(ts), np.concatenate(nets), n_times, max_weight)))
        sign = rng.choice([-1.0, 1.0], size=len(tr_r))
        sg.append(cum(candle_returns(tr_t, sign * tr_r - 2 * cost, n_times, max_weight)))

    if not m.any():                  # no trades: every random draw is also flat
        rs = sg = [0.0] * draws
    out = {"draws": draws}
    for name, dist in (("random_stocks", np.asarray(rs)), ("random_sign", np.asarray(sg))):
        out[name] = summarize_null(dist, actual)
        if keep_draws:
            out[name]["draws"] = dist.tolist()
    return out


def summarize_null(dist: np.ndarray, actual: float) -> dict:
    return {
        "median": float(np.median(dist)),
        "q05": float(np.quantile(dist, 0.05)),
        "q95": float(np.quantile(dist, 0.95)),
        "p_value": float((np.sum(dist >= actual) + 1) / (len(dist) + 1)),
    }
