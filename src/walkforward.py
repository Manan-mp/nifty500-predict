"""Walk-forward evaluation: several consecutive out-of-sample test blocks instead of one split.

    python -m src.walkforward [--quick] [--tf 1d 1h] [--folds 5] [--perm 100]

The last WF_TEST_FRAC of unique timestamps is cut into WF_FOLDS consecutive test blocks.
For each block the model is retrained on all earlier history (expanding window), with the
last part of that history as validation and SPLIT_GAP empty candles before validation and
before the test block. Every fold runs the same pipeline as src.train (fit_evaluate):
temperature and threshold are re-picked on that fold's validation set (top k fixed).

The fold test periods are chained into one out-of-sample equity curve. Permutation draws
are chained the same way, so the overall p-value covers the whole walk-forward period.

Outputs: results[/quick]/walkforward.json, walkforward_{tf}.png
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.backtest import summarize_null  # noqa: E402
from src.features import build_from_cache, feature_columns  # noqa: E402
from src.train import fit_evaluate  # noqa: E402
from src.universe import load_universe, quick_subset, sector_map  # noqa: E402

log = logging.getLogger("walkforward")


def make_folds(datetimes: pd.Series, n_folds: int = config.WF_FOLDS,
               test_frac: float = config.WF_TEST_FRAC, gap: int = config.SPLIT_GAP) -> list[dict]:
    """Timestamp boundaries per fold: train ends, val starts/ends, test starts/ends (inclusive)."""
    ts = np.sort(pd.unique(datetimes))
    n = len(ts)
    first_test = n - int(n * test_frac)
    edges = np.linspace(first_test, n, n_folds + 1).round().astype(int)
    val_share = config.VAL_FRAC / (config.TRAIN_FRAC + config.VAL_FRAC)
    folds = []
    for k in range(n_folds):
        a, b = edges[k], edges[k + 1]           # test block = ts[a:b]
        hist = a - gap                          # history = ts[:hist]
        n_va = int((hist - gap) * val_share)
        n_tr = hist - gap - n_va
        if n_tr <= 0 or n_va <= 0 or b <= a:
            raise ValueError(f"fold {k}: not enough history (n={n}, gap={gap})")
        folds.append({
            "fold": k + 1,
            "train_end": pd.Timestamp(ts[n_tr - 1]),
            "val_start": pd.Timestamp(ts[n_tr + gap]), "val_end": pd.Timestamp(ts[hist - 1]),
            "test_start": pd.Timestamp(ts[a]), "test_end": pd.Timestamp(ts[b - 1]),
        })
    return folds


def fold_index(dt: pd.Series, f: dict) -> dict[str, np.ndarray]:
    return {
        "train": np.where(dt <= f["train_end"])[0],
        "val": np.where((dt >= f["val_start"]) & (dt <= f["val_end"]))[0],
        "test": np.where((dt >= f["test_start"]) & (dt <= f["test_end"]))[0],
    }


def _sharpe_dd(r: np.ndarray, ppy: int) -> tuple[float, float]:
    sd = r.std(ddof=1)
    eq = np.cumprod(1 + r)
    return (float(r.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0,
            float((eq / np.maximum.accumulate(eq) - 1).min()))


def run_timeframe(tf: str, quick: bool, universe: pd.DataFrame, sectors: dict,
                  n_folds: int, perm: int,
                  n_seeds: int = config.LGBM_N_SEEDS) -> tuple[dict, list[pd.DataFrame]]:
    mode = "quick" if quick else "full"
    config.set_seeds()
    df = build_from_cache(tf, quick, universe, sectors)
    feats = feature_columns(tf)
    folds = make_folds(df["datetime"], n_folds)
    rows, curves = [], []
    null = {"random_stocks": [], "random_sign": []}
    for f in folds:
        t0 = time.time()
        idx = fold_index(df["datetime"], f)
        out = fit_evaluate(df, feats, idx, tf, mode, perm_draws=perm, keep_draws=True, n_seeds=n_seeds)
        bt, cal, res = out["bt"], out["cal"], out["res"]
        s, h = bt["strategy"], bt["buy_hold"]
        row = {
            **{k: str(v) for k, v in f.items() if k != "fold"}, "fold": f["fold"],
            "n_rows": {k: int(len(v)) for k, v in idx.items()},
            "best_iteration": int(out["model"].best_iteration),
            "temperature": cal.temperature, "threshold": cal.threshold, "top_k": bt["top_k"], "max_weight": bt["max_weight"],
            "val_sharpe": out["policy_val"]["sharpe"],
            "baseline_acc": res["baseline"]["accuracy"],
            "accuracy": res["lgbm_calibrated"]["accuracy"], "macro_f1": res["lgbm_calibrated"]["macro_f1"],
            "precision": res["lgbm_calibrated"]["acc_at_thr"],
            "coverage": res["lgbm_calibrated"]["coverage_at_thr"],
            "strategy": {k: s[k] for k in ("cumulative_return", "sharpe", "max_drawdown", "n_trades",
                                           "win_rate", "avg_exposure", "n_blocked_circuit")},
            "buy_hold": h,
        }
        if perm:
            p = bt["permutation"]
            row["p_random_stocks"] = p["random_stocks"]["p_value"]
            row["p_random_sign"] = p["random_sign"]["p_value"]
            for k in null:
                null[k].append(np.asarray(p[k]["draws"]))
        rows.append(row)
        c = out["curve"].assign(fold=f["fold"])
        curves.append(c)
        log.info("[%s] fold %d/%d test %s..%s: thr %.2f top %s | acc %.3f F1 %.3f prec %.3f cov %.3f | "
                 "ret %+.2f%% (B&H %+.2f%%) Sharpe %.2f | %.0fs", tf, f["fold"], n_folds,
                 f["test_start"].date(), f["test_end"].date(), cal.threshold, bt["top_k"],
                 row["accuracy"], row["macro_f1"], row["precision"] or float("nan"), row["coverage"],
                 s["cumulative_return"] * 100, h["cumulative_return"] * 100, s["sharpe"], time.time() - t0)
        del out
        gc.collect()

    # chain the fold test periods into one out-of-sample curve
    ppy = config.PERIODS_PER_YEAR[tf]
    strat_r = np.concatenate([np.diff(np.r_[1.0, c["strategy"].to_numpy()]) / np.r_[1.0, c["strategy"].to_numpy()[:-1]]
                              for c in curves])
    bh_r = np.concatenate([np.diff(np.r_[1.0, c["buy_hold"].to_numpy()]) / np.r_[1.0, c["buy_hold"].to_numpy()[:-1]]
                           for c in curves])
    # buy & hold scaled to each fold's average strategy exposure
    bhm_r = np.concatenate([np.diff(np.r_[1.0, c["buy_hold"].to_numpy()]) / np.r_[1.0, c["buy_hold"].to_numpy()[:-1]]
                            * r["strategy"]["avg_exposure"] for c, r in zip(curves, rows)])
    total = float(np.prod(1 + strat_r) - 1)
    sh, dd = _sharpe_dd(strat_r, ppy)
    bsh, bdd = _sharpe_dd(bh_r, ppy)

    def stat(key, sub=None):
        v = np.array([(r[key][sub] if sub else r[key]) for r in rows], dtype=float)
        return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}

    summary = {
        "n_folds": n_folds, "window": "expanding", "test_start": rows[0]["test_start"],
        "test_end": rows[-1]["test_end"],
        "oos_strategy": {"cumulative_return": total, "sharpe": sh, "max_drawdown": dd,
                         "n_trades": int(sum(r["strategy"]["n_trades"] for r in rows))},
        "oos_buy_hold": {"cumulative_return": float(np.prod(1 + bh_r) - 1), "sharpe": bsh, "max_drawdown": bdd},
        "oos_buy_hold_matched": {"cumulative_return": float(np.prod(1 + bhm_r) - 1),
                                 "sharpe": _sharpe_dd(bhm_r, ppy)[0], "max_drawdown": _sharpe_dd(bhm_r, ppy)[1]},
        "avg_exposure": float(np.mean([r["strategy"]["avg_exposure"] for r in rows])),
        "n_seeds": n_seeds,
        "folds_beating_buy_hold": int(sum(r["strategy"]["cumulative_return"] > r["buy_hold"]["cumulative_return"]
                                          for r in rows)),
        "folds_positive": int(sum(r["strategy"]["cumulative_return"] > 0 for r in rows)),
        "accuracy": stat("accuracy"), "macro_f1": stat("macro_f1"), "baseline_acc": stat("baseline_acc"),
        "precision": stat("precision"), "coverage": stat("coverage"),
        "fold_return": stat("strategy", "cumulative_return"), "fold_sharpe": stat("strategy", "sharpe"),
        "thresholds": [r["threshold"] for r in rows], "caps": [r["max_weight"] for r in rows],
        "folds_no_trade": int(sum(r["threshold"] > 1 for r in rows)),
    }
    if perm:
        summary["permutation"] = {"draws": perm}
        for k, dists in null.items():
            chained = np.prod(1 + np.vstack(dists), axis=0) - 1
            summary["permutation"][k] = summarize_null(chained, total)
    return {"summary": summary, "folds": rows}, curves


def plot_walkforward(tf: str, curves: list[pd.DataFrame], summ: dict, out) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    s_end, b_end, x0 = 1.0, 1.0, 0
    for c in curves:
        x = np.arange(x0, x0 + len(c))
        ax.plot(x, s_end * c["strategy"].to_numpy(), color="#3b6ea5", lw=1.5,
                label="Strategy (out of sample)" if x0 == 0 else None)
        ax.plot(x, b_end * c["buy_hold"].to_numpy(), color="#d08c34", lw=1.2, alpha=0.85,
                label="Equal-weight buy & hold" if x0 == 0 else None)
        s_end *= c["strategy"].iloc[-1]
        b_end *= c["buy_hold"].iloc[-1]
        ax.axvline(x0, color="grey", lw=0.6, ls=":")
        ax.text(x0, ax.get_ylim()[1] if x0 else 1, f" F{int(c['fold'].iloc[0])}", fontsize=7, va="top", color="grey")
        x0 += len(c)
    dts = pd.concat(curves)["datetime"].reset_index(drop=True)
    ticks = np.linspace(0, len(dts) - 1, 6).astype(int)
    ax.set_xticks(ticks, [pd.Timestamp(dts.iloc[i]).strftime("%Y-%m-%d") for i in ticks], fontsize=8)
    ax.axhline(1, color="grey", lw=0.6, ls="--")
    o = summ["oos_strategy"]
    ax.set_title(f"{tf}: walk-forward, {summ['n_folds']} folds, out-of-sample return "
                 f"{o['cumulative_return']:+.1%} (Sharpe {o['sharpe']:.2f}) vs buy & hold "
                 f"{summ['oos_buy_hold']['cumulative_return']:+.1%}", fontsize=10)
    ax.set_ylabel("Equity (start = 1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tf", nargs="*", default=config.TIMEFRAMES)
    ap.add_argument("--folds", type=int, default=config.WF_FOLDS)
    ap.add_argument("--perm", type=int, default=100, help="permutation draws per fold (0 = skip)")
    ap.add_argument("--seeds", type=int, default=config.LGBM_N_SEEDS, help="LightGBM seeds averaged per fit")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    uni = load_universe()
    sectors = sector_map(uni)
    if a.quick:
        uni = quick_subset(uni)
    rdir = config.get_paths(a.quick)["results"]
    path = rdir / "walkforward.json"
    res = json.loads(path.read_text()) if path.exists() else {"timeframes": {}}
    t0 = time.time()
    for tf in a.tf:
        log.info("[%s] walk-forward with %d folds", tf, a.folds)
        out, curves = run_timeframe(tf, a.quick, uni, sectors, a.folds, a.perm, a.seeds)
        res["timeframes"][tf] = out
        plot_walkforward(tf, curves, out["summary"], rdir / f"walkforward_{tf}.png")
        res.update({"mode": "quick" if a.quick else "full",
                    "generated_at": datetime.now().isoformat(timespec="seconds")})
        path.write_text(json.dumps(res, indent=1))
        s = out["summary"]
        log.info("[%s] OOS %s..%s: return %+.1f%% Sharpe %.2f vs B&H %+.1f%% | %d/%d folds beat B&H",
                 tf, s["test_start"][:10], s["test_end"][:10], s["oos_strategy"]["cumulative_return"] * 100,
                 s["oos_strategy"]["sharpe"], s["oos_buy_hold"]["cumulative_return"] * 100,
                 s["folds_beating_buy_hold"], s["n_folds"])
    log.info("done in %.1f min -> %s", (time.time() - t0) / 60, path)


if __name__ == "__main__":
    main()
