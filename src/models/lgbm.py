"""Global multiclass LightGBM per timeframe (all tickers pooled)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

import config


def class_weights(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return w


def train_lgbm(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
               rounds: int, log_every: int = 100) -> lgb.Booster:
    cw = class_weights(y_tr)
    dtr = lgb.Dataset(X_tr, y_tr, weight=cw[y_tr], categorical_feature=["sector"],
                      free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, weight=cw[y_va], categorical_feature=["sector"],
                      reference=dtr, free_raw_data=True)
    return lgb.train(
        config.LGBM_PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOP, verbose=False),
                   lgb.log_evaluation(log_every)],
    )


def predict_proba(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X, num_iteration=model.best_iteration)


def feature_importance(model: lgb.Booster) -> dict[str, float]:
    gain = model.feature_importance(importance_type="gain")
    total = gain.sum() or 1.0
    imp = {n: float(g / total) for n, g in zip(model.feature_name(), gain)}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))
