"""Break a timeframe's test-set backtest down by trade, by day and by side.

    python scripts/diagnose_backtest.py --tf 1d [--quick] [--top 10] [--perm 500]

Rebuilds the test split exactly as src.train does, scores it with the saved model and
calibrator, and prints where the strategy return comes from.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.backtest import permutation_test, positions  # noqa: E402
from src.dataset import assign_split, compute_splits  # noqa: E402
from src.features import build_from_cache  # noqa: E402
from src.predict import load_model  # noqa: E402
from src.universe import load_universe, quick_subset, sector_map  # noqa: E402


def test_trades(tf: str, quick: bool) -> tuple[pd.DataFrame, float]:
    uni = load_universe()
    sectors = sector_map(uni)
    if quick:
        uni = quick_subset(uni)
    df = build_from_cache(tf, quick, uni, sectors)
    split = assign_split(df, compute_splits(df["datetime"]))
    test = df[split == "test"].reset_index(drop=True)
    booster, meta, cal = load_model(tf, quick)
    p = cal.transform(booster.predict(test[meta["features"] + ["sector"]]))
    thr = cal.threshold
    t_idx = pd.factorize(test["datetime"], sort=True)[0]
    # circuit-locked entries skipped, then top k per candle
    test["pos"] = positions(p, thr, test["locked"].to_numpy(), t_idx, config.TOP_K)
    test["conf"] = p.max(1)
    test["net"] = test["pos"] * test["fwd_ret"] - 2 * config.COST_PER_SIDE
    return test, thr


def cum(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--perm", type=int, default=0, help="permutation draws (0 = skip)")
    a = ap.parse_args()
    pd.set_option("display.width", 160)

    test, thr = test_trades(a.tf, a.quick)
    times = np.sort(test["datetime"].unique())
    tr = test[test["pos"] != 0]
    daily = tr.groupby("datetime").agg(ret=("net", "mean"), n=("net", "size"),
                                       n_long=("pos", lambda s: (s == 1).sum()),
                                       n_short=("pos", lambda s: (s == -1).sum()))
    daily = daily.reindex(times).fillna({"ret": 0.0, "n": 0, "n_long": 0, "n_short": 0})
    mkt = test.groupby("datetime")["fwd_ret"].mean().reindex(times)
    daily["mkt"] = mkt
    logr = np.log1p(daily["ret"])

    print(f"== {a.tf}: threshold {thr:.2f}, {len(times)} candles, {len(tr)} trades "
          f"({(tr.pos == 1).sum()} long / {(tr.pos == -1).sum()} short)")
    print(f"strategy cumulative return {cum(daily['ret']):+.1%}, buy & hold {cum(mkt):+.1%}")
    active = daily[daily["n"] > 0]
    print(f"candles with >=1 trade: {len(active)} / {len(times)}; trades per active candle: "
          f"median {active['n'].median():.0f}, mean {active['n'].mean():.1f}, max {active['n'].max():.0f}")

    print("\n-- concentration: share of total log-return from the best candles")
    total = logr.sum()
    srt = logr.sort_values(ascending=False)
    for k in (1, 5, 10, 20):
        print(f"  best {k:>2} candles: {srt.head(k).sum() / total:6.1%} of log-return; "
              f"without them cumulative = {np.expm1(total - srt.head(k).sum()):+.1%}")

    print(f"\n-- top {a.top} candles by strategy return")
    print(daily.sort_values("ret", ascending=False).head(a.top).to_string(float_format="%.4f"))

    print("\n-- by side")
    for side, name in ((1, "long"), (-1, "short")):
        s = tr[tr["pos"] == side]
        d = s.groupby("datetime")["net"].mean().reindex(times, fill_value=0.0)
        print(f"  {name:5s}: {len(s):6d} trades, win {(s['net'] > 0).mean():.1%}, "
              f"avg net {s['net'].mean():+.4%}, side-only cumulative {cum(d):+.1%}")

    print("\n-- by trades-per-candle bucket (small buckets = concentrated bets)")
    bucket = pd.cut(daily["n"], [0, 1, 5, 20, 100, 10_000], right=True,
                    labels=["1", "2-5", "6-20", "21-100", ">100"])
    g = daily[daily["n"] > 0].groupby(bucket[daily["n"] > 0], observed=True)
    print(pd.DataFrame({"candles": g.size(), "mean_ret": g["ret"].mean(),
                        "log_ret_share": g.apply(lambda x: np.log1p(x["ret"]).sum()) / total})
          .to_string(float_format="%.4f"))

    print("\n-- correlation of daily strategy return with the market (equal-weight) return")
    act = daily["n"] > 0
    print(f"  corr {daily.loc[act, 'ret'].corr(daily.loc[act, 'mkt']):+.3f}; "
          f"net long fraction vs market: corr "
          f"{((daily.loc[act, 'n_long'] - daily.loc[act, 'n_short']) / daily.loc[act, 'n']).corr(daily.loc[act, 'mkt']):+.3f}")

    print(f"\n-- largest single-trade |fwd_ret| (possible data errors)")
    big = tr.reindex(tr["fwd_ret"].abs().sort_values(ascending=False).index).head(a.top)
    print(big[["ticker", "datetime", "close", "fwd_ret", "pos", "conf", "net"]].to_string(float_format="%.4f"))

    if a.perm:
        t_all = pd.Index(times).get_indexer(test["datetime"])
        res = permutation_test(test["fwd_ret"].to_numpy(), test["locked"].to_numpy(), t_all,
                               test["pos"].to_numpy(), len(times), config.COST_PER_SIDE, None,
                               a.perm, cum(daily["ret"]))
        print(f"\n-- permutation tests ({a.perm} draws, uncapped), actual {cum(daily['ret']):+.1%}")
        for name in ("random_stocks", "random_sign"):
            r = res[name]
            print(f"  {name:13s}: median {r['median']:+.1%}, 5-95% [{r['q05']:+.1%}, {r['q95']:+.1%}], "
                  f"p = {r['p_value']:.3f}")

if __name__ == "__main__":
    main()
