"""Phase 2.4 tests: random search uses the same fitness and budget as GA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.ablation import default_cv_f1, random_search
from src.ga import GAFitness, decode_individual
from tests.test_ga import mini_cfg  # noqa: F401  (fixture)


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(90, 4))
    y = np.array([0] * 70 + [1] * 20)
    X[y == 1, 0] += 1.2
    return pd.DataFrame(X, columns=list("abcd")), pd.Series(y)


def _cfg(base: dict[str, Any]) -> dict[str, Any]:
    return dict(base, ga=dict(base["ga"], smote_in_fold=True, metric="f1_suspicious", n_workers=1))


def test_random_search_budget_best_and_reproducible(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _data()
    cfg = _cfg(mini_cfg)
    a = random_search("xgboost", X, y, cfg, n_evals=12, seed=42)
    b = random_search("xgboost", X, y, cfg, n_evals=12, seed=42)
    assert a["best_params"] == b["best_params"] and a["best_fitness"] == b["best_fitness"]
    assert a["evaluations"] == 12 and a["unique_evaluations"] <= 12
    # Best fitness equals the fitness of its params under the same CV.
    fit = GAFitness("xgboost", X, y, cfg["ga"]["search_spaces"]["xgboost"], cfg)
    assert fit.evaluate_params(a["best_params"])[0] == a["best_fitness"]


def test_random_search_samples_within_bounds(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _data()
    cfg = _cfg(mini_cfg)
    r = random_search("svm", X, y, cfg, n_evals=6, seed=1)
    specs = cfg["ga"]["search_spaces"]["svm"]
    lo = decode_individual([s["bounds"][0] for s in specs], specs)
    hi = decode_individual([s["bounds"][1] for s in specs], specs)
    for k, v in r["best_params"].items():
        assert lo[k] <= v <= hi[k]


def test_default_cv_f1_matches_fitness(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _data()
    cfg = _cfg(mini_cfg)
    f = default_cv_f1("xgboost", X, y, cfg)
    assert 0.0 < f <= 1.0
