"""Phase 2.3 tests: class weights, threshold tuning, CV-only selection, bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.accuracy import (
    best_f1_threshold,
    bootstrap_f1,
    cross_threshold_f1,
    oof_scores,
    select_variant,
)
from src.ga import GAFitness, build_tuned_model, class_weight_ratio, run_ga
from tests.test_ga import mini_cfg  # noqa: F401  (fixture)


def _imbalanced(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(100, 4))
    y = np.array([0] * 80 + [1] * 20)
    X[y == 1, 0] += 1.5
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(4)]), pd.Series(y)


def test_best_f1_threshold_maximises_f1() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.65, 0.9])
    t = best_f1_threshold(y, s)
    best = max(f1_score(y, (s >= c).astype(int)) for c in s)
    assert f1_score(y, (s >= t).astype(int)) == pytest.approx(best)
    # Perfectly separable: threshold sits at the lowest positive score.
    assert best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(0.8)


def test_cross_threshold_f1_is_not_optimistic() -> None:
    """The honest estimate never beats choosing the threshold on all folds at once."""
    rng = np.random.default_rng(3)
    labels = [rng.integers(0, 2, 40) for _ in range(5)]
    scores = [lab + rng.normal(0, 0.8, 40) for lab in labels]
    honest = cross_threshold_f1(scores, labels)
    t_all = best_f1_threshold(np.concatenate(labels), np.concatenate(scores))
    in_sample = np.mean([f1_score(y, (s >= t_all).astype(int)) for s, y in zip(scores, labels)])
    assert 0.0 < honest <= in_sample + 1e-9


def test_select_variant_prefers_simpler_within_tolerance() -> None:
    assert select_variant({"V0": 0.900, "V1": 0.905, "V2": 0.950}) == "V2"
    assert select_variant({"V0": 0.900, "V1": 0.901, "V2": 0.9015}) == "V0"
    assert select_variant({"V0": 0.80, "V2": 0.81, "V1": 0.85, "V3": 0.851}) == "V1"
    with pytest.raises(ValueError):
        select_variant({})


def test_bootstrap_reproducible_and_paired() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.9, y, 1 - y)
    a = bootstrap_f1(y, pred, pred, n_boot=200)
    b = bootstrap_f1(y, pred, pred, n_boot=200)
    assert a == b
    assert a["diff_lo"] == a["diff_hi"] == 0.0  # identical predictions: zero difference
    assert a["f1_lo"] <= f1_score(y, pred) <= a["f1_hi"]


def test_class_weight_ratio_and_models() -> None:
    assert class_weight_ratio([0, 0, 0, 1]) == 3.0
    with pytest.raises(ValueError):
        class_weight_ratio([0, 0])
    cfg: dict[str, Any] = {"seed": 42, "models": {}}
    xgb = build_tuned_model("xgboost", {"n_estimators": 5}, cfg, 4.0)
    assert xgb.get_params()["scale_pos_weight"] == 4.0
    assert build_tuned_model("xgboost", {"n_estimators": 5}, cfg, None).get_params().get("scale_pos_weight") is None
    assert build_tuned_model("svm", {"C": 1.0}, cfg, 4.0).class_weight == "balanced"
    assert build_tuned_model("svm", {"C": 1.0}, cfg, None).class_weight is None


def test_class_weight_folds_skip_smote_and_use_fold_labels(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _imbalanced()
    cfg = dict(mini_cfg)
    cfg["ga"] = dict(mini_cfg["ga"], smote_in_fold=True, metric="f1_suspicious", imbalance="class_weight")
    fit = GAFitness("xgboost", X, y, cfg["ga"]["search_spaces"]["xgboost"], cfg)
    for (X_tr, y_tr, _, _), ratio, (tr_idx, _) in zip(fit.folds, fit.fold_weight_ratio, fit.splits):
        assert len(X_tr) == len(tr_idx)  # no synthetic rows added
        assert ratio == pytest.approx(class_weight_ratio(y.to_numpy()[tr_idx]))
    smote_cfg = dict(cfg, ga=dict(cfg["ga"], imbalance="smote"))
    fit_s = GAFitness("xgboost", X, y, smote_cfg["ga"]["search_spaces"]["xgboost"], smote_cfg)
    assert all(r is None for r in fit_s.fold_weight_ratio)
    assert len(fit_s.folds[0][0]) > len(fit.folds[0][0])  # SMOTE adds rows
    with pytest.raises(ValueError):
        GAFitness("xgboost", X, y, cfg["ga"]["search_spaces"]["xgboost"], dict(cfg, ga=dict(cfg["ga"], imbalance="x")))


def test_class_weight_changes_cache_hash_but_runs(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _imbalanced()
    base = dict(mini_cfg, ga=dict(mini_cfg["ga"], smote_in_fold=True, metric="f1_suspicious"))
    cw = dict(base, ga=dict(base["ga"], imbalance="class_weight"))
    r = run_ga("svm", X, y, cw, pop_size_override=4, n_gen_override=1, force=True)
    assert 0.0 < r["best_fitness"] <= 1.0
    from src.ga import compute_ga_cache_hash

    common: dict[str, Any] = {"model_name": "svm", "feature_set": "pso", "param_specs": [],
                              "X_train_shape": (1, 1), "y_train_shape": (1,), "feature_names": ["a"],
                              "seed": 42, "library_versions": {}}
    assert compute_ga_cache_hash(ga_cfg=base["ga"], **common) != compute_ga_cache_hash(ga_cfg=cw["ga"], **common)


def test_oof_scores_cover_training_set_once(mini_cfg: dict[str, Any]) -> None:  # noqa: F811
    X, y = _imbalanced(2)
    cfg = dict(mini_cfg, ga=dict(mini_cfg["ga"], smote_in_fold=True, metric="f1_suspicious"))
    scores, labels = oof_scores("xgboost", {"n_estimators": 10, "max_depth": 3, "learning_rate": 0.3}, X, y, cfg)
    assert sum(len(s) for s in scores) == len(X)
    assert sum(int(lab.sum()) for lab in labels) == int(y.sum())
