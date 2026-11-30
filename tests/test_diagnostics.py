"""Unit tests for the token-proxy diagnostic helpers.

Synthetic data only; the full diagnostic needs the raw CSV and is not run here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from src import pipeline_a as pipeline_a_module
from src.diagnostics import (
    evaluate_token_proxy_rule,
    format_token_proxy_summary,
    run_token_proxy_diagnostic,
    token_category,
    token_proxy_rule_predictions,
)


@pytest.fixture
def token_values() -> pd.Series:
    """Raw token column covering blank, whitespace, '0', missing and real tokens."""
    return pd.Series([" ", "", "   ", "0", np.nan, None, "USDT", "WETH", " 0 "])


def test_token_category_classification(token_values: pd.Series) -> None:
    """Whitespace-only is blank, NaN/None is missing, '0' stays '0', others are other."""
    assert token_category(token_values).tolist() == [
        "blank", "blank", "blank", "0", "missing", "missing", "other", "other", "0",
    ]


def test_rule_predicts_suspicious_only_for_blank(token_values: pd.Series) -> None:
    """The rule flags exactly the blank/whitespace rows."""
    assert token_proxy_rule_predictions(token_values).tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0]


def test_evaluate_rule_confusion_and_crosstab(token_values: pd.Series) -> None:
    """Known labels give a known confusion matrix and category cross-tab."""
    y = pd.Series([1, 1, 0, 0, 0, 0, 1, 0, 0])
    res = evaluate_token_proxy_rule(token_values, y)
    m = res["metrics"]
    # blank rows: idx 0,1 are suspicious (TP), idx 2 benign (FP); idx 6 suspicious missed (FN)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 5)
    assert res["n"] == 9
    assert res["crosstab"]["blank"] == {"0": 1, "1": 2}
    assert res["crosstab"]["0"] == {"0": 2, "1": 0}
    assert res["crosstab"]["missing"] == {"0": 2, "1": 0}
    assert res["crosstab"]["other"] == {"0": 1, "1": 1}
    assert sum(sum(v.values()) for v in res["crosstab"].values()) == 9
    assert res["majority_baseline"]["accuracy"] == pytest.approx(6 / 9)


def test_format_summary_lists_every_variant() -> None:
    """The summary table has one row per rule, pipeline variant and model."""
    y = pd.Series([1, 0, 0, 1])
    vals = pd.Series([" ", "0", np.nan, "USDT"])
    rule = evaluate_token_proxy_rule(vals, y)
    model = {"metrics": rule["metrics"]}
    payload = {
        "single_column_rule": {"pipeline_a_cleaned": rule, "pipeline_b_test": rule},
        "pipeline_a": {"current_pso": {"models": {"xgboost": model}}},
        "pipeline_b": {"current_b": {"models": {"xgboost": model, "svm": model}}},
    }
    text = format_token_proxy_summary(payload)
    assert "accuracy" in text and "mcc" in text
    assert "rule(blank->suspicious) [pipeline_a_cleaned]" in text
    assert "A / current_pso / xgboost" in text
    assert "B / current_b / svm" in text
    assert len(text.splitlines()) == 2 + 2 + 1 + 2


def _synthetic_raw_df() -> pd.DataFrame:
    """Synthetic raw frame: suspicious rows have a blank most-sent token, benign have '0'."""
    rng = np.random.default_rng(5)
    n_0, n_1 = 320, 80
    X = np.vstack([rng.normal(0.0, 1.0, (n_0, 3)), rng.normal(1.5, 1.0, (n_1, 3))])
    df = pd.DataFrame(X, columns=["f_0", "f_1", "f_2"])
    df["unnamed_0"] = range(len(df))
    df["index"] = range(len(df))
    df["address"] = [f"0x{i:05x}" for i in range(len(df))]
    df["flag"] = [0] * n_0 + [1] * n_1
    df["erc20_most_sent_token_type"] = ["0"] * n_0 + [" "] * n_1
    df["erc20_most_rec_token_type"] = ["TOK"] * (n_0 + n_1)
    return df


def test_run_token_proxy_diagnostic_end_to_end_synthetic(tmp_path: Path) -> None:
    """The full diagnostic runs on synthetic data with PSO and the PSO cache stubbed out."""
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["results"] = str(tmp_path)
    pso_calls: list[dict[str, Any]] = []

    def fake_run_pso(X: pd.DataFrame, y: pd.Series, cfg_in: dict[str, Any], **kw: Any) -> dict[str, Any]:
        pso_calls.append({"columns": list(X.columns), **kw})
        selected = [c for c in ("f_0", "f_1") if c in X.columns]
        return {
            "selected_features": selected,
            "best_rmse": 0.2,
            "evaluations": 1,
            "n_selected": len(selected),
        }

    real_build = pipeline_a_module.build_pipeline_a_data

    def fake_build_a(cfg_in: dict[str, Any], feature_set: str = "pso", features: list[str] | None = None):
        # Stand-in for the cached PSO selection, which includes the proxy column.
        return real_build(cfg_in, features=features or ["f_0", "erc20_most_sent_token_type"])

    df = _synthetic_raw_df()
    with (
        patch("src.diagnostics.load_raw", return_value=(df, {})),
        patch("src.pipeline_a.load_raw", return_value=(df, {})),
        patch("src.pipeline_b.load_raw", return_value=(df, {})),
        patch("src.diagnostics.run_pso", side_effect=fake_run_pso),
        patch("src.pipeline_b.run_pso", side_effect=fake_run_pso),
        patch("src.diagnostics.build_pipeline_a_data", side_effect=fake_build_a),
    ):
        res = run_token_proxy_diagnostic(cfg)

    payload = res["payload"]
    assert payload["token_proxy_column"] == "erc20_most_sent_token_type"
    assert payload["single_column_rule"]["pipeline_a_cleaned"]["metrics"]["accuracy"] == 1.0
    assert payload["single_column_rule"]["pipeline_b_test"]["metrics"]["accuracy"] == 1.0
    assert set(payload["pipeline_a"]) == {"current_pso", "pso_minus_proxy", "pso_rerun_no_token"}
    assert set(payload["pipeline_b"]) == {"current_b", "b_minus_proxy", "b_rerun_no_token"}
    assert "erc20_most_sent_token_type" in payload["pipeline_a"]["current_pso"]["features"]
    assert "erc20_most_sent_token_type" not in payload["pipeline_a"]["pso_minus_proxy"]["features"]
    assert payload["pipeline_a"]["pso_rerun_no_token"]["pso"]["n_selected"] == 2
    assert set(payload["pipeline_b"]["current_b"]["models"]) == {
        "xgboost", "svm", "isolation_forest", "cart", "lof",
    }
    assert payload["pipeline_b"]["b_rerun_no_token"]["pso"]["n_selected"] == 2

    # Fresh PSO runs: token columns removed from the pool, distinct cache namespaces
    a_call, b_call = (c for c in pso_calls if c["pipeline"].endswith("no_token"))
    assert a_call["pipeline"] == "pipeline_a_no_token"
    assert b_call["pipeline"] == "pipeline_b_no_token"
    for call in (a_call, b_call):
        assert not {"erc20_most_sent_token_type", "erc20_most_rec_token_type"} & set(call["columns"])

    out = json.loads(res["out_file"].read_text())
    assert res["out_file"].name.startswith("phase1_9_token_proxy_")
    assert "single_column_rule" in out
    assert "A / pso_rerun_no_token / svm" in format_token_proxy_summary(payload)
