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


def selective(p: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float]:
    """Accuracy on rows with confidence >= thr, and the fraction of such rows."""
    conf = p.max(axis=1)
    mask = conf >= thr
    cov = float(mask.mean())
    acc = float((p[mask].argmax(1) == y[mask]).mean()) if mask.any() else float("nan")
    return acc, cov


def choose_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, list[dict]]:
    """Pick thr in 0.50..0.80 maximising accuracy * coverage^0.25 (coverage >= MIN_COVERAGE).

    The 0.25 exponent favours accuracy while still penalising thresholds that leave
    almost no signals. Falls back to DEFAULT_CONF if no threshold has enough coverage.
    """
    rows, best, best_thr = [], -1.0, config.DEFAULT_CONF
    for thr in config.CONF_GRID:
        acc, cov = selective(p, y, thr)
        score = acc * cov ** 0.25 if cov >= config.MIN_COVERAGE else float("nan")
        rows.append({"thr": thr, "acc": acc, "coverage": cov, "score": score})
        if not np.isnan(score) and score > best:
            best, best_thr = score, thr
    return float(best_thr), rows


def signals(p: np.ndarray, thr: float) -> np.ndarray:
    """Class name if confident, else 'No signal'."""
    names = np.array(config.CLASSES, dtype=object)[p.argmax(1)]
    return np.where(p.max(1) >= thr, names, "No signal")


class Calibrator:
    """Temperature + confidence threshold on top of LightGBM probabilities."""

    def __init__(self, temperature: float = 1.0, threshold: float = config.DEFAULT_CONF):
        self.temperature, self.threshold = temperature, threshold
        self.threshold_table: list[dict] = []

    def fit(self, p_val: np.ndarray, y_val: np.ndarray) -> "Calibrator":
        self.temperature = fit_temperature(p_val, y_val)
        self.threshold, self.threshold_table = choose_threshold(self.transform(p_val), y_val)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return apply_temperature(p, self.temperature)

    def to_dict(self) -> dict:
        return {"temperature": self.temperature, "threshold": self.threshold}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(d["temperature"], d["threshold"])
