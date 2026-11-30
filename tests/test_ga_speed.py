"""Phase 2.2 tests: GA speed-ups must not change GA results.

Covers parallel evaluation (process pool), duplicate reuse, fold-wise SMOTE
done once per fold, and the cache hash ignoring speed-only settings.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score

from src.ga import (
    SPEED_ONLY_GA_KEYS,
    compute_ga_cache_hash,
    make_ga_fitness,
    resolve_n_workers,
    run_ga,
)
from src.models import build_svm, fit_predict_scores
from tests.test_ga import mini_cfg, synthetic_train_data  # noqa: F401  (fixtures)


def _cfg(base: dict[str, Any], **ga: Any) -> dict[str, Any]:
    cfg = dict(base)
    cfg["ga"] = dict(base["ga"], **ga)
    return cfg


def _imbalanced(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, 4))
    y = np.array([0] * 64 + [1] * 16)
    X[y == 1, 0] += 1.5
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(4)]), pd.Series(y)


@pytest.mark.parametrize("model", ["xgboost", "svm", "isolation_forest"])
@pytest.mark.parametrize("smote_in_fold", [False, True])
def test_parallel_and_reuse_match_serial(
    model: str,
    smote_in_fold: bool,
    mini_cfg: dict[str, Any],  # noqa: F811
) -> None:
    """Serial without reuse (pre-2.2 behaviour) == 2 workers with reuse."""
    X, y = _imbalanced()
    metric = "f1_suspicious" if smote_in_fold else "accuracy"
    kw: dict[str, Any] = {"model_name": model, "X_train": X, "y_train": y,
                          "pop_size_override": 6, "n_gen_override": 3, "force": True}
    serial = run_ga(cfg=_cfg(mini_cfg, smote_in_fold=smote_in_fold, metric=metric,
                             n_workers=1, reuse_duplicates=False), **kw)
    fast = run_ga(cfg=_cfg(mini_cfg, smote_in_fold=smote_in_fold, metric=metric,
                           n_workers=2, reuse_duplicates=True), **kw)
    assert fast["best_individual"] == serial["best_individual"]
    assert fast["best_params"] == serial["best_params"]
    assert fast["best_fitness"] == serial["best_fitness"]
    assert fast["logbook"] == serial["logbook"]
    assert fast["evaluations"] == serial["evaluations"]
    assert serial["unique_evaluations"] == serial["evaluations"]
    assert fast["unique_evaluations"] <= fast["evaluations"]
    assert fast["n_workers"] == 2 and serial["n_workers"] == 1


def test_reuse_skips_duplicates_serially(
    synthetic_train_data: tuple[pd.DataFrame, pd.Series],  # noqa: F811
    mini_cfg: dict[str, Any],  # noqa: F811
) -> None:
    """Reuse on/off gives the same GA; reuse runs fewer or equal model evaluations."""
    X, y = synthetic_train_data
    kw: dict[str, Any] = {"model_name": "isolation_forest", "X_train": X, "y_train": y,
                          "pop_size_override": 8, "n_gen_override": 4, "force": True}
    off = run_ga(cfg=_cfg(mini_cfg, reuse_duplicates=False), **kw)
    on = run_ga(cfg=_cfg(mini_cfg, reuse_duplicates=True), **kw)
    assert on["best_individual"] == off["best_individual"]
    assert on["logbook"] == off["logbook"]
    assert on["unique_evaluations"] <= off["unique_evaluations"] == off["evaluations"]


def test_smote_once_per_fold_matches_per_evaluation(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    """Precomputed fold-wise SMOTE gives the same fitness as SMOTE inside each evaluation."""
    X, y = _imbalanced(1)
    cfg = _cfg(mini_cfg, smote_in_fold=True, metric="f1_suspicious")
    specs = cfg["ga"]["search_spaces"]["svm"]
    fitness = make_ga_fitness("svm", X, y, specs, cfg)
    params = {"C": 1.0, "gamma": 0.1}

    # Reference: the pre-2.2 loop, resampling inside the evaluation.
    scores = []
    for tr, va in fitness.splits:
        X_tr = pd.DataFrame(X.to_numpy()[tr], columns=X.columns)
        y_tr = pd.Series(y.to_numpy()[tr])
        X_tr, y_tr = SMOTE(k_neighbors=5, random_state=42).fit_resample(X_tr, y_tr)
        X_va = pd.DataFrame(X.to_numpy()[va], columns=X.columns)
        pred, _ = fit_predict_scores("svm", build_svm(params, cfg), X_tr, y_tr, X_va)
        scores.append(f1_score(y.to_numpy()[va], pred, pos_label=1, zero_division=0.0))
    expected = float(np.mean(scores))

    got, _ = fitness.evaluate_params(params)
    assert got == expected
    assert fitness.evaluate_params(params)[0] == got  # repeatable


def test_cache_hash_ignores_speed_settings(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    """n_workers and reuse_duplicates never change the GA cache hash."""
    common: dict[str, Any] = {
        "model_name": "svm", "feature_set": "pso",
        "param_specs": mini_cfg["ga"]["search_spaces"]["svm"],
        "X_train_shape": (60, 4), "y_train_shape": (60,), "feature_names": ["a", "b", "c", "d"],
        "seed": 42, "library_versions": {"x": "1"},
    }
    base = compute_ga_cache_hash(ga_cfg=dict(mini_cfg["ga"]), **common)
    fast = compute_ga_cache_hash(
        ga_cfg=dict(mini_cfg["ga"], n_workers=8, reuse_duplicates=False), **common
    )
    assert base == fast
    assert set(SPEED_ONLY_GA_KEYS) == {"n_workers", "reuse_duplicates"}
    # A real setting still changes it.
    assert compute_ga_cache_hash(ga_cfg=dict(mini_cfg["ga"], cv_folds=5), **common) != base


def test_resolve_n_workers() -> None:
    assert resolve_n_workers({}) == 1
    assert resolve_n_workers({"n_workers": 3}) == 3
    assert resolve_n_workers({"n_workers": 0}) == max(1, os.cpu_count() or 1)
    assert resolve_n_workers({"n_workers": "auto"}) == max(1, os.cpu_count() or 1)


def test_compare_runs_flags_any_difference() -> None:
    from src.speed_check import compare_runs

    ref = {"best_params": {"C": 43.66, "gamma": 0.77}, "best_fitness": 0.925, "evaluations": 629,
           "test_metrics": {"accuracy": 0.9762, "f1": 0.9252, "confusion_matrix": [[1494, 39], [4, 266]]}}
    same = compare_runs({**ref, "test_metrics": dict(ref["test_metrics"])}, ref)
    assert same["identical"] and same["differences"] == {}

    changed = compare_runs({**ref, "best_params": {"C": 43.66, "gamma": 0.78},
                            "test_metrics": {**ref["test_metrics"], "f1": 0.92}}, ref)
    assert not changed["identical"]
    assert set(changed["differences"]) == {"best_params", "test_f1"}
