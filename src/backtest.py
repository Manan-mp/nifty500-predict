"""One-candle long/short backtest on the test set, versus equal-weight buy-and-hold."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _stats(r: pd.Series, periods_per_year: int) -> dict:
    eq = (1 + r).cumprod()
    sd = r.std()
    dd = (eq / eq.cummax() - 1).min() if len(eq) else 0.0
    return {
        "cumulative_return": float(eq.iloc[-1] - 1) if len(eq) else 0.0,
        "sharpe": float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0,
        "max_drawdown": float(dd),
    }


def run_backtest(meta: pd.DataFrame, probs: np.ndarray, threshold: float, tf: str,
                 cost: float = config.COST_PER_SIDE) -> tuple[dict, pd.DataFrame]:
    """meta: test rows with ticker, datetime, fwd_ret. probs: calibrated ensemble probabilities.

    Long confident Up, short confident Down, hold one candle, pay `cost` per side.
    Each timestamp's portfolio return is the equal-weight mean of that candle's trades
    (0 if there are none). Buy-and-hold is the equal-weight mean next-candle return of
    every stock.
    """
    conf, pred = probs.max(1), probs.argmax(1)
    pos = np.where((pred == 2) & (conf >= threshold), 1, np.where((pred == 0) & (conf >= threshold), -1, 0))
    df = pd.DataFrame({"datetime": meta["datetime"].to_numpy(), "fwd_ret": meta["fwd_ret"].to_numpy(),
                       "pos": pos})
    trades = df[df["pos"] != 0].copy()
    trades["net"] = trades["pos"] * trades["fwd_ret"] - 2 * cost

    times = np.sort(df["datetime"].unique())
    strat = trades.groupby("datetime")["net"].mean().reindex(times, fill_value=0.0)
    bh = df.groupby("datetime")["fwd_ret"].mean().reindex(times)
    ppy = config.PERIODS_PER_YEAR[tf]
    res = {
        "strategy": {
            **_stats(strat, ppy),
            "n_trades": int(len(trades)),
            "n_long": int((trades["pos"] == 1).sum()),
            "n_short": int((trades["pos"] == -1).sum()),
            "win_rate": float((trades["net"] > 0).mean()) if len(trades) else float("nan"),
            "avg_trade_net": float(trades["net"].mean()) if len(trades) else float("nan"),
        },
        "buy_hold": _stats(bh, ppy),
        "cost_per_side": cost,
        "threshold": threshold,
    }
    curve = pd.DataFrame({"datetime": times, "strategy": (1 + strat.to_numpy()).cumprod(),
                          "buy_hold": (1 + bh.to_numpy()).cumprod()})
    return res, curve
