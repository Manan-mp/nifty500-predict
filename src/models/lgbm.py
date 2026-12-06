"""Global multiclass LightGBM model, trained on all stocks pooled.

Sector is a categorical feature, classes are balanced with sample weights, and training
stops early on the validation multi-logloss.
"""
from __future__ import annotations

from pathlib import Path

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


class SeedEnsemble:
    """Several LightGBM models that differ only in their random seed; probabilities are averaged.

    Averaging makes the probabilities (and so the policy picked on them) less sensitive to
    tiny run-to-run differences. Exposes predict() and best_iteration like a Booster.
    """

    def __init__(self, models: list[lgb.Booster]):
        self.models = models

    @property
    def best_iteration(self) -> int:
        return int(round(np.mean([m.best_iteration or m.current_iteration() for m in self.models])))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X, num_iteration=m.best_iteration or None) for m in self.models], axis=0)

    def save(self, d: Path) -> None:
        for old in d.glob("lgbm*.txt"):
            old.unlink()
        for i, m in enumerate(self.models):
            m.save_model(str(d / f"lgbm_{i}.txt"), num_iteration=m.best_iteration or None)

    @classmethod
    def load(cls, d: Path) -> "SeedEnsemble":
        files = sorted(d.glob("lgbm*.txt"))     # also reads a single legacy lgbm.txt
        if not files:
            raise FileNotFoundError(f"no lgbm*.txt in {d}")
        return cls([lgb.Booster(model_file=str(f)) for f in files])


def train_ensemble(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
                   rounds: int = config.LGBM_ROUNDS["full"], n_seeds: int = config.LGBM_N_SEEDS,
                   params: dict | None = None) -> SeedEnsemble:
    return SeedEnsemble([train_lgbm(X_tr, y_tr, X_va, y_va, rounds,
                                    {**(params or {}), "seed": config.SEED + k}) for k in range(n_seeds)])


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, SeedEnsemble):
        return model.predict(X)
    return model.predict(X, num_iteration=model.best_iteration or None)


def feature_importance(model) -> dict[str, float]:
    """Share of total gain per feature (averaged over seeds), sorted descending."""
    models = model.models if isinstance(model, SeedEnsemble) else [model]
    share = np.zeros(len(models[0].feature_name()))
    for m in models:
        gain = m.feature_importance(importance_type="gain")
        share += gain / (gain.sum() or 1.0)
    share /= len(models)
    pairs = sorted(zip(models[0].feature_name(), share), key=lambda kv: -kv[1])
    return {k: float(v) for k, v in pairs}
