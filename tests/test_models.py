"""Seed ensemble: averages member probabilities, round-trips through save/load."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.lgbm import SeedEnsemble, feature_importance, predict_proba, train_ensemble  # noqa: E402


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "sector": pd.Categorical(rng.choice(["x", "y"], n))})
    y = np.digitize(X["a"] + 0.5 * rng.normal(size=n), [-0.5, 0.5])
    return X, y


def test_seed_ensemble_averages_and_roundtrips(tmp_path):
    X, y = _data()
    ens = train_ensemble(X[:400], y[:400], X[400:], y[400:], rounds=30, n_seeds=3,
                         params={"min_data_in_leaf": 20, "num_leaves": 7})
    assert len(ens.models) == 3
    p = predict_proba(ens, X[400:])
    members = np.mean([m.predict(X[400:], num_iteration=m.best_iteration or None) for m in ens.models], axis=0)
    assert np.allclose(p, members) and np.allclose(p.sum(1), 1)
    (tmp_path / "lgbm.txt").write_text("stale")       # legacy single-model file is replaced
    ens.save(tmp_path)
    assert sorted(f.name for f in tmp_path.glob("lgbm*.txt")) == ["lgbm_0.txt", "lgbm_1.txt", "lgbm_2.txt"]
    assert np.allclose(SeedEnsemble.load(tmp_path).predict(X[400:]), p, atol=1e-9)
    imp = feature_importance(ens)
    assert np.isclose(sum(imp.values()), 1) and max(imp, key=imp.get) == "a"
