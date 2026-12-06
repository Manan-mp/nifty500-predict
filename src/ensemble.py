"""Calibration (temperature scaling) and confidence threshold, both fitted on val only.

The model stack is the majority-class baseline plus LightGBM. This module turns raw
LightGBM probabilities into calibrated probabilities and a tradeable signal.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

import config

EPS = 1e-7


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda t: nll(apply_temperature(p, t), y), bounds=(0.25, 5.0),
                          method="bounded")
    return float(res.x)


def signal_mask(p: np.ndarray, thr: float) -> np.ndarray:
    """Rows that become a tradeable signal: predicted Up or Down with confidence >= thr."""
    pred = p.argmax(1)
    return (pred != 1) & (p.max(1) >= thr)


def selective(p: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float]:
    """Precision of the Up/Down signals at thr, and the share of rows that are signals.

    Confident Neutral predictions are never traded, so they are not counted.
    """
    mask = signal_mask(p, thr)
    cov = float(mask.mean())
    acc = float((p[mask].argmax(1) == y[mask]).mean()) if mask.any() else float("nan")
    return acc, cov


def signals(p: np.ndarray, thr: float) -> np.ndarray:
    """'Up'/'Down' if it is a confident directional call, else 'No signal'."""
    names = np.array(config.CLASSES, dtype=object)[p.argmax(1)]
    return np.where(signal_mask(p, thr), names, "No signal")


class Calibrator:
    """Temperature + confidence threshold on top of LightGBM probabilities.

    fit() sets the temperature. The threshold is chosen afterwards on validation together
    with the position cap (src.backtest.choose_policy) and assigned to `threshold`.
    """

    def __init__(self, temperature: float = 1.0, threshold: float = config.DEFAULT_CONF):
        self.temperature, self.threshold = temperature, threshold

    def fit(self, p_val: np.ndarray, y_val: np.ndarray) -> "Calibrator":
        self.temperature = fit_temperature(p_val, y_val)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return apply_temperature(p, self.temperature)

    def to_dict(self) -> dict:
        return {"temperature": self.temperature, "threshold": self.threshold}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(d["temperature"], d["threshold"])
