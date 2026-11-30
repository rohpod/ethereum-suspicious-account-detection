"""Phase 3.3 SHAP helpers on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.explain import (
    compute_shap,
    per_account_explanations,
    rank_correlation,
    rank_importance,
    token_category,
    top_k_overlap,
    value_marker,
)


@pytest.fixture(scope="module")
def fitted() -> tuple[XGBClassifier, pd.DataFrame]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=["strong", "medium", "weak", "noise"])
    logit = 3 * X["strong"] + 1.5 * X["medium"] + 0.3 * X["weak"]
    y = (logit + rng.normal(scale=0.5, size=300) > 0).astype(int)
    model = XGBClassifier(n_estimators=30, max_depth=3, random_state=0, n_jobs=1)
    model.fit(X, y)
    return model, X


def test_shap_plus_base_equals_margin(fitted: tuple[XGBClassifier, pd.DataFrame]) -> None:
    model, X = fitted
    values, base, err = compute_shap(model, X)
    margin = model.predict(X, output_margin=True)
    assert values.shape == X.shape
    np.testing.assert_allclose(values.sum(axis=1) + base, margin, atol=1e-4)
    assert err < 1e-4


def test_rank_importance_orders_by_mean_abs() -> None:
    values = np.array([[0.1, -2.0, 0.0], [-0.3, 1.0, 0.0]])
    ranking = rank_importance(values, ["a", "b", "c"])
    assert [r["feature"] for r in ranking] == ["b", "a", "c"]
    assert [r["rank"] for r in ranking] == [1, 2, 3]
    assert ranking[0]["mean_abs_shap"] == pytest.approx(1.5)
    assert sum(r["share"] for r in ranking) == pytest.approx(1.0)
    assert ranking[2]["share"] == 0.0


def test_rank_importance_on_model_finds_strong_first(fitted: tuple[XGBClassifier, pd.DataFrame]) -> None:
    model, X = fitted
    values, _, _ = compute_shap(model, X)
    ranked = [r["feature"] for r in rank_importance(values, list(X.columns))]
    assert ranked[:2] == ["strong", "medium"]


def test_top_k_overlap() -> None:
    out = top_k_overlap(["a", "b", "c", "d"], {"b", "d", "z"}, k=3)
    assert out == {"k": 3, "in_reference": 1, "features_in": ["b"], "features_out": ["a", "c"]}
    assert top_k_overlap(["a"], [], k=10)["in_reference"] == 0


def test_rank_correlation() -> None:
    assert rank_correlation(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)
    assert rank_correlation(["a", "b", "c"], ["c", "b", "a"]) == pytest.approx(-1.0)


def test_per_account_top_k() -> None:
    values = np.array([[0.1, -0.5, 0.3], [0.0, 0.2, -0.1]])
    raw = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]})
    tops = per_account_explanations(values, ["x", "y", "z"], raw, k=2)
    assert [t["feature"] for t in tops[0]] == ["y", "z"]
    assert tops[0][0] == {"feature": "y", "value": 3.0, "shap": -0.5}
    assert [t["feature"] for t in tops[1]] == ["y", "z"]


def test_value_marker_and_token_category() -> None:
    d = value_marker(np.array([True, True, False, False]), np.array([1, 0, 1, 0]), "r")
    assert d == {"rule": "r", "n": 2, "suspicious_rate": 0.5, "share_of_suspicious": 0.5}
    assert [token_category(v) for v in [np.nan, " ", "0", "OMG"]] == ["missing", "blank", "0", "named token"]
