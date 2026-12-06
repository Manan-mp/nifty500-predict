"""Gradio dashboard: Stock Predictor, Market Scanner and Model Performance.

    python app.py            # local
    python app.py --share    # public link (automatic in Colab)
    python app.py --quick    # use the quick-mode models
"""
from __future__ import annotations

import argparse
import json

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

import config
from src import predict as P
from src.universe import load_universe

QUICK: bool | None = None   # None = auto (full models if present, else quick)
DISCLAIMER = ("**Educational project, not financial advice.** Signals come from a machine-learning "
              "model trained on historical Yahoo Finance data, which may be delayed (about 15 min for NSE).")
COLORS = {"Up": "#1a7f37", "Down": "#cf222e", "Neutral": "#6e7781", "No signal": "#6e7781"}
CSS = """
.signal-card {border-radius: 12px; padding: 18px 22px; color: #fff;}
.signal-card h2 {margin: 0; font-size: 2rem; color: #fff;}
.signal-card p {margin: 4px 0 0 0; color: #fff; opacity: .92;}
"""


def ticker_choices() -> list[tuple[str, str]]:
    uni = load_universe().set_index("ticker")
    out = []
    for t in P.available_tickers(QUICK):
        name = uni["Company Name"].get(t, "") if "Company Name" in uni else ""
        out.append((f"{t.removesuffix('.NS')} | {name}", t))
    return sorted(out)


# --------------------------------------------------------------------------- tab 1
def signal_card(r: dict) -> str:
    sig = r["signal"]
    color = COLORS.get(sig, "#6e7781")
    arrow = {"Up": "▲", "Down": "▼", "Neutral": "■"}.get(sig, "●")
    if sig == "No signal" and r["threshold"] > 1:
        sub = (f"Model leans <b>{r['prediction']}</b> ({r['confidence']:.1%}), but no confidence "
               "threshold was profitable on validation, so this timeframe never signals.")
    elif sig == "No signal":
        sub = (f"Model leans <b>{r['prediction']}</b> but confidence {r['confidence']:.1%} is below the "
               f"{r['threshold']:.0%} threshold.")
    else:
        sub = f"Confidence {r['confidence']:.1%} (threshold {r['threshold']:.0%})"
    return (f"<div class='signal-card' style='background:{color}'>"
            f"<p>{r['ticker']} · next {r['timeframe']} candle</p>"
            f"<h2>{arrow} {sig}</h2><p>{sub}</p>"
            f"<p>Latest closed candle: {r['candle_time']} IST · close ₹{r['close']:,.2f}</p></div>")


def prob_chart(r: dict) -> go.Figure:
    names = list(r["probabilities"])
    vals = [r["probabilities"][n] for n in names]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[COLORS[n] for n in names],
                           text=[f"{v:.1%}" for v in vals], textposition="outside"))
    fig.add_hline(y=r["threshold"], line_dash="dash", line_color="#888",
                  annotation_text=f"threshold {r['threshold']:.0%}")
    fig.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%", title="Probability"),
                      margin=dict(l=40, r=20, t=40, b=30), height=320, template="none",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#8b949e"),
                      title="Class probabilities (calibrated)")
    return fig


def run_predict(ticker: str, tf: str):
    if not ticker:
        return "<p>Pick a stock first.</p>", None, None
    try:
        r = P.predict(ticker, tf, QUICK)
    except Exception as e:  # noqa: BLE001
        return f"<p style='color:#cf222e'>Prediction failed: {e}</p>", None, None
    ind = pd.DataFrame({"Indicator": list(r["indicators"]),
                        "Value": [f"{v:.2f}" if k == "RSI(14)" else f"{v:.4f}"
                                  for k, v in r["indicators"].items()]})
    return signal_card(r), prob_chart(r), ind


# --------------------------------------------------------------------------- tab 2
def _fmt_scan(df: pd.DataFrame, side: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame({"Info": ["No data"]})
    col = "p_up" if side == "Up" else "p_down"
    return pd.DataFrame({
        "Stock": df["ticker"].str.removesuffix(".NS"),
        "Sector": df["sector_name"],
        "Close": df["close"].round(2),
        f"P({side})": (df[col] * 100).round(1).astype(str) + "%",
        "Prediction": df["prediction"],
        "Signal": df["signal"],
    })


def run_scan(tf: str, progress=gr.Progress()):
    progress(0.1, desc=f"Downloading latest {tf} candles for all stocks…")
    try:
        res = P.scan(tf, top_n=10, quick=QUICK)
    except Exception as e:  # noqa: BLE001
        return f"Scan failed: {e}", None, None
    c = res["counts"]
    status = (f"Scored **{res['n_scored']}** stocks on **{tf}** · latest candle {res['latest_candle']} IST · "
              f"predictions: Up {c.get('Up', 0)}, Down {c.get('Down', 0)}, Neutral {c.get('Neutral', 0)}. "
              f"Yahoo data may be delayed. A stock is a tradeable call only when its Signal column "
              f"shows Up/Down (confidence above the threshold).")
    return status, _fmt_scan(res["up"], "Up"), _fmt_scan(res["down"], "Down")


# --------------------------------------------------------------------------- tab 3
def load_metrics() -> dict | None:
    rdir = config.get_paths(QUICK if QUICK is not None else
                            not (config.RESULTS_DIR / "metrics.json").exists())["results"]
    p = rdir / "metrics.json"
    return (json.loads(p.read_text()), rdir) if p.exists() else (None, rdir)


def metrics_tables():
    m, _ = load_metrics()
    if not m:
        return pd.DataFrame({"Info": ["No metrics yet: run python -m src.train"]}), None
    rows, bt_rows = [], []
    labels = {"baseline": "Majority baseline", "lgbm": "LightGBM (raw)",
              "lgbm_calibrated": "LightGBM (calibrated)"}
    for tf, d in m["timeframes"].items():
        for k, name in labels.items():
            r = d["models"][k]
            rows.append({"Timeframe": tf, "Model": name, "Accuracy": round(r["accuracy"], 4),
                         "Macro-F1": round(r["macro_f1"], 4),
                         "Signal precision": None if r["acc_at_thr"] != r["acc_at_thr"] else round(r["acc_at_thr"], 4),
                         "Signal coverage": round(r["coverage_at_thr"], 4),
                         "Threshold": d["calibration"]["threshold"]})
        s, b = d["backtest"]["strategy"], d["backtest"]["buy_hold"]
        bt_rows.append({"Timeframe": tf, "Trades": s["n_trades"],
                        "Win rate": round(s["win_rate"], 4) if s["win_rate"] == s["win_rate"] else None,
                        "Strategy return": f"{s['cumulative_return']:.2%}", "Strategy Sharpe": round(s["sharpe"], 2),
                        "Buy & hold return": f"{b['cumulative_return']:.2%}", "Buy & hold Sharpe": round(b["sharpe"], 2),
                        "Test period": f"{d['splits']['test_start'][:10]} to {d['splits']['test_end'][:10]}"})
    return pd.DataFrame(rows), pd.DataFrame(bt_rows)


def perf_images(tf: str):
    _, rdir = load_metrics()
    imgs = [rdir / f"{k}_{tf}.png" for k in ("confusion", "equity", "importance")]
    return [str(p) if p.exists() else None for p in imgs]


# --------------------------------------------------------------------------- layout
def build_app() -> gr.Blocks:
    choices = ticker_choices()
    default = next((v for _, v in choices if v == "RELIANCE.NS"), choices[0][1] if choices else None)
    m, _ = load_metrics()
    mode_note = f"Models: **{m.get('mode', '?')}** run" if m else ""
    with gr.Blocks(title="Nifty 500 Movement Predictor") as demo:
        gr.Markdown("# 📈 Nifty 500 Next-Candle Predictor\n"
                    "Predicts whether the **next candle** of a Nifty 500 stock will be **Up**, **Down** or "
                    "**Neutral** (move smaller than half the ATR) on 5m, 15m, 1h and 1d timeframes, using a "
                    f"global LightGBM model per timeframe. {mode_note}")
        with gr.Tab("Stock Predictor"):
            with gr.Row():
                tk = gr.Dropdown(choices=choices, value=default, label="Stock (type to search)",
                                 filterable=True, scale=3)
                tf = gr.Radio(config.TIMEFRAMES, value="1d", label="Timeframe", scale=2)
                btn = gr.Button("Predict", variant="primary", scale=1)
            card = gr.HTML()
            with gr.Row():
                chart = gr.Plot(label="Probabilities")
                ind = gr.Dataframe(label="Key indicators (latest closed candle)", interactive=False)
            btn.click(run_predict, [tk, tf], [card, chart, ind])
            tk.change(run_predict, [tk, tf], [card, chart, ind])
            tf.change(run_predict, [tk, tf], [card, chart, ind])
        with gr.Tab("Market Scanner"):
            with gr.Row():
                stf = gr.Radio(config.TIMEFRAMES, value="1d", label="Timeframe")
                sbtn = gr.Button("Scan all stocks", variant="primary")
            status = gr.Markdown("Downloads the latest candles for every stock (about 1–2 minutes for 500 stocks).")
            with gr.Row():
                up = gr.Dataframe(label="Top 10 bullish (highest Up probability)", interactive=False)
                down = gr.Dataframe(label="Top 10 bearish (highest Down probability)", interactive=False)
            sbtn.click(run_scan, [stf], [status, up, down])
        with gr.Tab("Model Performance"):
            gr.Markdown("All numbers are on the held-out **test** period (the last 15% of time, never "
                        "seen during training or tuning).")
            mt, bt = metrics_tables()
            gr.Dataframe(value=mt, label="Classification metrics (test)", interactive=False)
            gr.Dataframe(value=bt, label="Backtest on test: long confident Up, short confident Down, "
                                         "1 candle, 0.05% cost per side", interactive=False)
            ptf = gr.Radio(config.TIMEFRAMES, value="1d", label="Timeframe for charts")
            im1 = gr.Image(label="Confusion matrices", type="filepath")
            with gr.Row():
                im2 = gr.Image(label="Equity curve", type="filepath")
                im3 = gr.Image(label="Feature importance", type="filepath")
            ptf.change(perf_images, [ptf], [im1, im2, im3])
            demo.load(perf_images, [ptf], [im1, im2, im3])
        gr.Markdown("---\n" + DISCLAIMER)
        if default:
            demo.load(run_predict, [tk, tf], [card, chart, ind])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--quick", action="store_true", help="use quick-mode models")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.quick:
        QUICK = True
        P.load_model.cache_clear()
    build_app().launch(share=a.share or config.in_colab(), server_port=a.port, css=CSS,
                       theme=gr.themes.Soft())
