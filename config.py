"""Central configuration: timeframes, splits, thresholds, paths and seeds."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
UNIVERSE_CSV = DATA_DIR / "nifty500.csv"


def get_paths(quick: bool = False) -> dict[str, Path]:
    """Quick mode keeps its own data/models/results so it never overwrites the full run."""
    sub = "quick" if quick else ""
    paths = {
        "data": DATA_DIR / sub,
        "models": MODELS_DIR / sub,
        "results": RESULTS_DIR / sub,
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


# --------------------------------------------------------------------------- universe
UNIVERSE_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
QUICK_N_TICKERS = 30

# --------------------------------------------------------------------------- data
TIMEFRAMES = ["5m", "15m", "1h", "1d"]
INTRADAY = {"5m", "15m", "1h"}
# yfinance history limits per interval
PERIODS = {"5m": "60d", "15m": "60d", "1h": "730d", "1d": "10y"}
TF_MINUTES = {"5m": 5, "15m": 15, "1h": 60, "1d": 375}
CONTEXT_TICKERS = {"nifty": "^NSEI", "vix": "^INDIAVIX"}
BATCH_SIZE_DOWNLOAD = 50
DOWNLOAD_RETRIES = 3
CACHE_MAX_AGE_HOURS = 12
TZ = "Asia/Kolkata"
SESSION_START = "09:15"
SESSION_END = "15:30"
# minimum candles a ticker needs on a timeframe to be kept
MIN_ROWS = {"5m": 1000, "15m": 400, "1h": 300, "1d": 150}
# Recently listed stocks fail on the full period; retry them with shorter ones.
FALLBACK_PERIODS = {"5m": ["30d"], "15m": ["30d"], "1h": ["max", "365d"], "1d": ["max", "1y"]}

# Higher-timeframe context merged into each timeframe
HIGHER_TF = {"5m": ["1h", "1d"], "15m": ["1h", "1d"], "1h": ["1d"], "1d": []}

# Candles per year, used to annualise the Sharpe ratio
PERIODS_PER_YEAR = {"5m": 75 * 252, "15m": 25 * 252, "1h": 7 * 252, "1d": 252}

# Live prediction: how much recent history to fetch per timeframe
LIVE_PERIODS = {"5m": "5d", "15m": "1mo", "1h": "6mo", "1d": "2y"}

# --------------------------------------------------------------------------- features / labels
# Model inputs are raw: one-candle close returns and volume changes, each lag separately.
RAW_RET_LAGS = 12              # r_lag0 .. r_lag11
RAW_VOL_LAGS = 6               # dv_lag0 .. dv_lag5
RAW_MKT_LAGS = 6               # Nifty one-candle returns, lags 0..5
RAW_HTF_LAGS = 3               # higher-timeframe closed-candle returns, lags 0..2
LABEL_ATR_MULT = 0.5          # thr = 0.5 * ATR% at time t
CLASSES = ["Down", "Neutral", "Up"]   # label ids 0, 1, 2

# --------------------------------------------------------------------------- splits
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test = remainder
# Candles left empty between splits. Covers the longest look-back (12 return lags, the
# label's ATR(14), 6 market lags) plus the 1-candle label horizon with a wide margin, so no
# row in one split shares data with another.
SPLIT_GAP = 64

# --------------------------------------------------------------------------- models
SEED = 42

LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": SEED,
    "deterministic": True,     # same data + same machine -> identical model
    "force_row_wise": True,
}
LGBM_ROUNDS = {"full": 1500, "quick": 300}
LGBM_EARLY_STOP = 50
# Models per fit with seeds SEED, SEED+1, ...; probabilities averaged. Tested 3 on the 1d
# walk-forward: model metrics became near-identical across base seeds, but the backtest
# spread did not shrink (the policy choice dominates), so the default stays at 1 (3x cheaper).
LGBM_N_SEEDS = 1


# --------------------------------------------------------------------------- ensemble / backtest
# Threshold on the top class probability (3 classes, so it lies in [1/3, 1]). Chosen on
# validation together with the position cap, by backtest Sharpe after costs.
CONF_GRID = [round(x, 2) for x in np.arange(0.34, 0.801, 0.02)]
DEFAULT_CONF = 0.60
MIN_VAL_TRADES = 200           # policy search ignores threshold/cap pairs with fewer val trades
# Robust policy search (single best grid cell proved unstable between near-identical models):
POLICY_SMOOTH = 2              # score = mean val Sharpe over thresholds within +-2 grid steps
POLICY_SUBPERIODS = 3          # val is cut into this many consecutive blocks ...
POLICY_MIN_POSITIVE_SUB = 2    # ... and a pair must have positive Sharpe in at least this many
# If no pair passes (positive smoothed Sharpe + sub-period check), the model abstains: the
# threshold is set above any possible probability, so it produces no signals.
NO_TRADE_THR = 1.01
COST_PER_SIDE = 0.0005         # 0.05 % per side
# A candle counts as circuit-locked if it closes at its high (low) and is up (down) at least
# this much from the previous session's close. Entries on locked candles are skipped.
LOCK_MIN_DAY_MOVE = 0.045
# Top k above the threshold: per candle, at most the TOP_K most confident qualifying Up/Down
# calls are traded, each with 1/TOP_K of capital (unused slots stay in cash). Fixed, not
# searched: a per-fold cap search made exposure swing 33-66% between near-identical models.
TOP_K = 10
PERM_DRAWS = 200               # permutation-test draws for the backtest p-values

# --------------------------------------------------------------------------- walk-forward
WF_FOLDS = 5                   # consecutive out-of-sample test blocks
WF_TEST_FRAC = 0.5             # the test blocks together cover the last 50% of timestamps
# Each fold trains on all history before its test block (expanding window); the last
# VAL_FRAC / (TRAIN_FRAC + VAL_FRAC) of that history is the fold's validation set.


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False
