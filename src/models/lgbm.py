"""Global multiclass LightGBM model, trained on all stocks pooled.

Sector is a categorical feature, classes are balanced with sample weights, and training
stops early on the validation multi-logloss.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

import config

CATEGORICAL = ["sector"]


def balanced_weights(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Weight each row by n / (k * count(class)), like sklearn's class_weight='balanced'."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = len(y) / (n_classes * np.maximum(counts, 1.0))
    return w[y]


def _cats(X: pd.DataFrame) -> list[str]:
    return [c for c in CATEGORICAL if c in X.columns]


def train_lgbm(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
               rounds: int = config.LGBM_ROUNDS["full"], params: dict | None = None) -> lgb.Booster:
    params = {**config.LGBM_PARAMS, **(params or {})}
    cats = _cats(X_tr)
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=balanced_weights(y_tr),
                      categorical_feature=cats, free_raw_data=True)
    dva = lgb.Dataset(X_va, label=y_va, weight=balanced_weights(y_va),
                      categorical_feature=cats, reference=dtr, free_raw_data=True)
    return lgb.train(
        params, dtr, num_boost_round=rounds, valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOP, verbose=False),
                   lgb.log_evaluation(100)],
    )


def predict_proba(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X, num_iteration=model.best_iteration or None)


def feature_importance(model: lgb.Booster) -> dict[str, float]:
    """Share of total gain per feature, sorted descending."""
    gain = model.feature_importance(importance_type="gain")
    total = gain.sum() or 1.0
    pairs = sorted(zip(model.feature_name(), gain / total), key=lambda kv: -kv[1])
    return {k: float(v) for k, v in pairs}
