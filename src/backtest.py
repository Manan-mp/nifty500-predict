"""One-candle long/short backtest versus equal-weight buy-and-hold.

Rules:
* Long confident Up, short confident Down, hold one candle, pay `cost` per side.
* Skip entries on circuit-locked candles (a long at an upper-circuit close, a short at a
  lower-circuit close would not fill).
* Top k above a threshold: in each candle only Up/Down calls with confidence >= threshold
  qualify, and of those at most the k most confident are traded (ranked by model confidence
  only). Each trade gets 1/k of capital; unused slots stay in cash. k is fixed
  (config.TOP_K); the threshold is chosen on validation (choose_policy: smoothed Sharpe after
  costs, must hold on most validation sub-periods, otherwise the model abstains).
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


def positions(probs: np.ndarray, threshold: float, locked: np.ndarray | None = None,
              t_idx: np.ndarray | None = None, top_k: int | None = None) -> np.ndarray:
    """+1 long / -1 short / 0 flat.

    Circuit-locked entries are removed first, then (if top_k and t_idx are given) only the
    top_k most confident remaining calls per candle are kept.
    """
    pred = probs.argmax(1)
    sig = signal_mask(probs, threshold)
    pos = np.where(sig & (pred == 2), 1, np.where(sig & (pred == 0), -1, 0))
    if locked is not None:
        pos = np.where(pos * locked == 1, 0, pos)   # long & upper lock, or short & lower lock
    if top_k is not None and t_idx is not None:
        pos = keep_top_k(pos, probs.max(1), t_idx, top_k)
    return pos


def keep_top_k(pos: np.ndarray, conf: np.ndarray, t_idx: np.ndarray, k: int) -> np.ndarray:
    """Zero all but the k highest-confidence nonzero positions in each candle."""
    idx = np.flatnonzero(pos)
    if not len(idx):
        return pos
    order = idx[np.lexsort((-conf[idx], t_idx[idx]))]       # by candle, most confident first
    t_sorted = t_idx[order]
    first = np.r_[0, np.flatnonzero(np.diff(t_sorted)) + 1]
    rank = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
    out = pos.copy()
    out[order[rank >= k]] = 0
    return out


def candle_returns(t_idx: np.ndarray, net: np.ndarray, n_times: int, max_weight: float | None) -> np.ndarray:
    """Portfolio return per candle: each trade weighted min(1/n, max_weight)."""
    n = np.bincount(t_idx, minlength=n_times)
    w = 1.0 / np.maximum(n, 1)
    if max_weight is not None:
        w = np.minimum(w, max_weight)
    return np.bincount(t_idx, weights=net, minlength=n_times) * w


def run_backtest(meta: pd.DataFrame, probs: np.ndarray, threshold: float, tf: str,
                 cost: float = config.COST_PER_SIDE, top_k: int | None = config.TOP_K,
                 perm_draws: int = 0, keep_draws: bool = False) -> tuple[dict, pd.DataFrame]:
    """meta: rows with ticker, datetime, fwd_ret, locked. probs: calibrated probabilities.

    top_k=None trades every qualifying call with weight 1/n (no limit).
    """
    locked = meta["locked"].to_numpy() if "locked" in meta else None
    fwd = meta["fwd_ret"].to_numpy()
    times, t_all = np.unique(meta["datetime"].to_numpy(), return_inverse=True)
    max_weight = 1.0 / top_k if top_k else None
    unlocked = positions(probs, threshold)
    pos = positions(probs, threshold, locked, t_all, top_k)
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
            # qualifying calls dropped because their candle was circuit-locked
            "n_blocked_circuit": int(((unlocked != 0) & (positions(probs, threshold, locked) == 0)).sum()),
            "n_signals": int((unlocked != 0).sum()),
            "win_rate": float((net > 0).mean()) if m.any() else float("nan"),
            "avg_trade_net": float(net.mean()) if m.any() else float("nan"),
            "avg_exposure": float(exposure.mean()),
        },
        "buy_hold": _stats(bh, ppy),
        # buy & hold scaled down to the strategy's average share of capital in use
        "buy_hold_matched": _stats(bh * exposure.mean(), ppy),
        "cost_per_side": cost,
        "threshold": threshold,
        "top_k": top_k,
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
                  top_k: int | None = config.TOP_K,
                  cost: float = config.COST_PER_SIDE,
                  min_trades: int = config.MIN_VAL_TRADES,
                  smooth: int = config.POLICY_SMOOTH,
                  n_sub: int = config.POLICY_SUBPERIODS,
                  min_pos_sub: int = config.POLICY_MIN_POSITIVE_SUB) -> tuple[float, float, list[dict]]:
    """Pick the confidence threshold on validation, robustly, for a fixed top_k.

    For every threshold the backtest Sharpe after costs is computed on the whole validation
    set and on `n_sub` consecutive blocks of it. A threshold is eligible if it has
    >= `min_trades` trades, positive Sharpe in >= `min_pos_sub` blocks, and a positive score,
    where the score is the mean full-val Sharpe over thresholds within +-`smooth` grid steps.
    Smoothing keeps the pick off isolated lucky cells. The eligible threshold with the best
    score wins (ties: higher threshold). If none is eligible the model abstains
    (NO_TRADE_THR, which produces no signals).
    Returns (threshold, weight per position = 1/top_k, table with one row per threshold).
    """
    cap = 1.0 / top_k if top_k else None
    locked = meta["locked"].to_numpy() if "locked" in meta else None
    fwd = meta["fwd_ret"].to_numpy()
    times, t_all = np.unique(meta["datetime"].to_numpy(), return_inverse=True)
    blocks = np.array_split(np.arange(len(times)), n_sub)
    ppy = config.PERIODS_PER_YEAR[tf]
    rows = []
    for thr in thr_grid:
        pos = positions(probs, thr, locked, t_all, top_k)
        m = pos != 0
        n_tr = int(m.sum())
        net = pos[m] * fwd[m] - 2 * cost
        prec = float((probs[m].argmax(1) == y[m]).mean()) if n_tr else float("nan")
        r = candle_returns(t_all[m], net, len(times), cap) if n_tr else np.zeros(len(times))
        rows.append({"thr": float(thr), "top_k": top_k, "max_weight": cap, "n_trades": n_tr,
                     "precision": prec, "coverage": n_tr / len(fwd),
                     "sharpe": _sharpe(r, ppy),
                     "sub_sharpe": [_sharpe(r[b], ppy) for b in blocks],
                     "cumulative_return": float(np.prod(1 + r) - 1)})
    # smoothed score along the threshold axis
    sh = np.array([r["sharpe"] for r in rows])
    for i, row in enumerate(rows):
        row["score"] = float(sh[max(0, i - smooth):i + smooth + 1].mean())
        row["eligible"] = bool(row["n_trades"] >= min_trades and row["score"] > 0
                               and sum(s > 0 for s in row["sub_sharpe"]) >= min_pos_sub)
    ok = [r for r in rows if r["eligible"]]
    if not ok:
        return float(config.NO_TRADE_THR), cap, rows
    best = max(ok, key=lambda d: (round(d["score"], 6), d["thr"]))
    return best["thr"], cap, rows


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
