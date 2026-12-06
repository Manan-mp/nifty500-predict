"""Train the baseline + LightGBM for every timeframe, calibrate, evaluate on test, save all.

    python -m src.train [--quick] [--tf 5m 1d]

Outputs:
    models[/quick]/{tf}/lgbm.txt, meta.json
    results[/quick]/metrics.json, confusion_{tf}.png, equity_{tf}.png/.csv, importance_{tf}.png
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

import config  # noqa: E402
from src import backtest, ensemble  # noqa: E402
from src.dataset import assign_split, compute_splits  # noqa: E402
from src.features import build_from_cache, feature_columns  # noqa: E402
from src.models import lgbm as lgbm_mod  # noqa: E402
from src.universe import load_universe, quick_subset, sector_map  # noqa: E402

log = logging.getLogger("train")
MODEL_NAMES = ["baseline", "lgbm", "lgbm_calibrated"]
MODEL_LABELS = {"baseline": "Majority baseline", "lgbm": "LightGBM (raw)",
                "lgbm_calibrated": "LightGBM (calibrated)"}


def evaluate(p: np.ndarray, y: np.ndarray, thr: float) -> dict:
    pred = p.argmax(1)
    sel_acc, cov = ensemble.selective(p, y, thr)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "acc_at_thr": sel_acc,
        "coverage_at_thr": cov,
    }


# --------------------------------------------------------------------------- plots
def plot_confusions(tf: str, res: dict, out) -> None:
    names = [m for m in MODEL_NAMES if m in res and m != "lgbm"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.9))
    for ax, m in zip(np.atleast_1d(axes), names):
        cm = np.asarray(res[m]["confusion"], dtype=float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                        fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(3), config.CLASSES)
        ax.set_yticks(range(3), config.CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{MODEL_LABELS[m]}\nacc {res[m]['accuracy']:.3f}  macro-F1 {res[m]['macro_f1']:.3f}",
                     fontsize=9)
    fig.suptitle(f"{tf}: test confusion matrices (row-normalised)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_equity(tf: str, curve: pd.DataFrame, bt: dict, out) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(curve))
    ax.plot(x, curve["strategy"], label=f"Strategy ({bt['strategy']['n_trades']} trades)", lw=1.5)
    ax.plot(x, curve["buy_hold"], label="Equal-weight buy & hold", lw=1.2, alpha=0.8)
    ticks = np.linspace(0, len(curve) - 1, 6).astype(int)
    ax.set_xticks(ticks, [pd.Timestamp(curve["datetime"].iloc[i]).strftime("%Y-%m-%d") for i in ticks],
                  fontsize=8)
    ax.axhline(1, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("Equity (start = 1)")
    ax.set_title(f"{tf}: test-set backtest, {bt['cost_per_side'] * 100:.2f}% cost per side, "
                 + ("no trades (validation found no robust policy)" if bt["threshold"] > 1 else
                    f"threshold {bt['threshold']:.2f}, cap {bt['max_weight'] * 100:.0f}% per position"),
                 fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_importance(tf: str, imp: dict, out, top: int = 20) -> None:
    items = list(imp.items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#3b6ea5")
    ax.set_xlabel("Share of total gain")
    ax.set_title(f"{tf}: LightGBM feature importance (top {top})")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- fit + evaluate
BT_COLS = ["ticker", "datetime", "fwd_ret", "locked"]


def fit_evaluate(df: pd.DataFrame, feats: list[str], idx: dict, tf: str, mode: str,
                 perm_draws: int = 0, keep_draws: bool = False,
                 n_seeds: int = config.LGBM_N_SEEDS) -> dict:
    """Train on idx['train'], calibrate and pick (threshold, cap) on idx['val'], score idx['test'].

    Used by the single split (src.train) and by every walk-forward fold (src.walkforward).
    """
    y = df["label"].to_numpy()
    y_va, y_te = y[idx["val"]], y[idx["test"]]
    X = df[feats + ["sector"]]

    t0 = time.time()
    model = lgbm_mod.train_ensemble(X.iloc[idx["train"]], y[idx["train"]], X.iloc[idx["val"]], y_va,
                                    rounds=config.LGBM_ROUNDS[mode], n_seeds=n_seeds)
    p_va = lgbm_mod.predict_proba(model, X.iloc[idx["val"]])
    p_te = lgbm_mod.predict_proba(model, X.iloc[idx["test"]])
    t_lgb = time.time() - t0

    # calibration (temperature), then threshold + position cap: validation only
    cal = ensemble.Calibrator().fit(p_va, y_va)
    p_va_cal, p_cal = cal.transform(p_va), cal.transform(p_te)
    thr, cap, policy = backtest.choose_policy(df.iloc[idx["val"]][BT_COLS], p_va_cal, y_va, tf)
    cal.threshold = thr

    prior = np.bincount(y[idx["train"]], minlength=3) / len(idx["train"])
    p_base = np.tile(prior, (len(y_te), 1))
    res = {
        "baseline": evaluate(p_base, y_te, thr),
        "lgbm": evaluate(p_te, y_te, thr),
        "lgbm_calibrated": evaluate(p_cal, y_te, thr),
    }
    bt, curve = backtest.run_backtest(df.iloc[idx["test"]][BT_COLS], p_cal, thr, tf, max_weight=cap,
                                      perm_draws=perm_draws, keep_draws=keep_draws)
    best_val = next((r for r in policy if r["thr"] == thr and r["max_weight"] == cap),
                    {"thr": thr, "max_weight": cap, "n_trades": 0, "sharpe": 0.0, "score": 0.0,
                     "cumulative_return": 0.0, "no_trade": True})
    return {"model": model, "cal": cal, "res": res, "bt": bt, "curve": curve, "prior": prior,
            "policy_search_val": policy, "policy_val": best_val, "t_lgb": t_lgb}


# --------------------------------------------------------------------------- per timeframe
def run_timeframe(tf: str, quick: bool, universe: pd.DataFrame, sectors: dict) -> dict:
    mode = "quick" if quick else "full"
    paths = config.get_paths(quick)
    mdir = paths["models"] / tf
    mdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    config.set_seeds()

    log.info("[%s] building features", tf)
    df = build_from_cache(tf, quick, universe, sectors)
    feats = feature_columns(tf)
    splits = compute_splits(df["datetime"])
    split = assign_split(df, splits)
    idx = {k: np.where(split == k)[0] for k in ("train", "val", "test")}
    y_te = df["label"].to_numpy()[idx["test"]]
    log.info("[%s] %d tickers, rows train/val/test = %d/%d/%d, %d features", tf,
             df["ticker"].nunique(), len(idx["train"]), len(idx["val"]), len(idx["test"]), len(feats))

    out = fit_evaluate(df, feats, idx, tf, mode, perm_draws=config.PERM_DRAWS)
    model, cal, res, bt, curve, prior = (out[k] for k in ("model", "cal", "res", "bt", "curve", "prior"))
    model.save(mdir)
    imp = lgbm_mod.feature_importance(model)
    pv = out["policy_val"]
    log.info("[%s] LightGBM best_iter %d (%.0fs); T %.3f; policy on val: %s cap %.0f%% "
             "(val Sharpe %.2f, smoothed %.2f, %d trades)", tf, model.best_iteration, out["t_lgb"],
             cal.temperature, "NO TRADE" if pv.get("no_trade") else f"thr {cal.threshold:.2f}",
             bt["max_weight"] * 100, pv["sharpe"], pv["score"], pv["n_trades"])

    rdir = paths["results"]
    curve.to_csv(rdir / f"equity_{tf}.csv", index=False)
    plot_confusions(tf, res, rdir / f"confusion_{tf}.png")
    plot_equity(tf, curve, bt, rdir / f"equity_{tf}.png")
    plot_importance(tf, imp, rdir / f"importance_{tf}.png")

    meta = {
        "tf": tf, "mode": mode, "features": feats, "sectors": sectors,
        "calibration": cal.to_dict(), "max_weight": bt["max_weight"],
        "tickers": sorted(df["ticker"].unique().tolist()),
        "splits": splits.as_dict(), "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (mdir / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("[%s] test: baseline acc %.4f | LightGBM acc %.4f F1 %.4f | signals: precision %.4f "
             "coverage %.4f | backtest %d trades, cum %.4f vs B&H %.4f", tf, res["baseline"]["accuracy"],
             res["lgbm_calibrated"]["accuracy"], res["lgbm_calibrated"]["macro_f1"],
             res["lgbm_calibrated"]["acc_at_thr"], res["lgbm_calibrated"]["coverage_at_thr"],
             bt["strategy"]["n_trades"], bt["strategy"]["cumulative_return"],
             bt["buy_hold"]["cumulative_return"])

    return {
        "n_tickers": int(df["ticker"].nunique()),
        "n_rows": {k: int(len(v)) for k, v in idx.items()},
        "splits": splits.as_dict(),
        "class_balance_train": {c: float(p) for c, p in zip(config.CLASSES, prior)},
        "class_balance_test": {c: float(p) for c, p in
                               zip(config.CLASSES, np.bincount(y_te, minlength=3) / len(y_te))},
        "calibration": cal.to_dict(),
        "policy_val": pv,
        "policy_search_val": out["policy_search_val"],
        "models": res,
        "backtest": bt,
        "lgbm_best_iteration": int(model.best_iteration),
        "feature_importance_top20": dict(list(imp.items())[:20]),
        "seconds": {"lgbm": round(out["t_lgb"], 1), "total": round(time.time() - t_start, 1)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tf", nargs="*", default=config.TIMEFRAMES)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    uni = load_universe()
    sectors = sector_map(uni)        # full-universe map so quick & full share sector ids
    if a.quick:
        uni = quick_subset(uni)
    paths = config.get_paths(a.quick)
    mpath = paths["results"] / "metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {"timeframes": {}}
    log.info("mode=%s timeframes=%s", "quick" if a.quick else "full", a.tf)

    t0 = time.time()
    for tf in a.tf:
        metrics["timeframes"][tf] = run_timeframe(tf, a.quick, uni, sectors)
        metrics.update({
            "mode": "quick" if a.quick else "full",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "label_rule": (f"Up if next return > {config.LABEL_ATR_MULT} x ATR%, Down if < "
                           f"-{config.LABEL_ATR_MULT} x ATR%, else Neutral"),
            "cost_per_side": config.COST_PER_SIDE,
        })
        mpath.write_text(json.dumps(metrics, indent=1))   # save after each timeframe
        gc.collect()
    metrics["last_run_seconds"] = round(time.time() - t0, 1)
    metrics["last_run_timeframes"] = a.tf
    mpath.write_text(json.dumps(metrics, indent=1))
    log.info("done in %.1f min -> %s", (time.time() - t0) / 60, mpath)


if __name__ == "__main__":
    main()
