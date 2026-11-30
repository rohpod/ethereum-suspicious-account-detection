"""Unit tests for Phase 2.1 profiling (src/profiling.py and timing hooks).

Synthetic data and tiny budgets only; the real-data profile is run by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.ga import run_ga
from src.models import build_xgboost, fit_predict_scores
from src.profiling import (
    EVAL_COMPONENTS,
    StageTimer,
    format_markdown,
    latest_result,
    machine_info,
    stage_shares,
    summarise_eval_timings,
)
from tests.test_ga import mini_cfg, synthetic_train_data  # noqa: F401  (fixtures)


def test_fit_predict_scores_timings_optional(
    synthetic_train_data: tuple[pd.DataFrame, pd.Series],  # noqa: F811
    mini_cfg: dict[str, Any],  # noqa: F811
) -> None:
    """Timing dict is filled when given and predictions are unchanged."""
    X, y = synthetic_train_data
    p1, s1 = fit_predict_scores("xgboost", build_xgboost(cfg=mini_cfg), X, y, X)
    t: dict[str, float] = {}
    p2, s2 = fit_predict_scores("xgboost", build_xgboost(cfg=mini_cfg), X, y, X, timings=t)
    assert set(t) == {"fit", "predict"}
    assert t["fit"] >= 0.0 and t["predict"] >= 0.0
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(s1, s2)


@pytest.mark.parametrize("model", ["xgboost", "svm", "isolation_forest"])
@pytest.mark.parametrize("smote_in_fold", [False, True])
def test_ga_timing_does_not_change_results(
    model: str,
    smote_in_fold: bool,
    synthetic_train_data: tuple[pd.DataFrame, pd.Series],  # noqa: F811
    mini_cfg: dict[str, Any],  # noqa: F811
) -> None:
    """Same seed with timing on and off gives the same GA result."""
    X, y = synthetic_train_data
    cfg = dict(mini_cfg)
    cfg["ga"] = dict(cfg["ga"], smote_in_fold=smote_in_fold)
    kw: dict[str, Any] = {
        "model_name": model, "X_train": X, "y_train": y, "cfg": cfg,
        "pop_size_override": 4, "n_gen_override": 2, "force": True,
    }
    off = run_ga(**kw)
    on = run_ga(**kw, record_timing=True)
    assert "eval_timings" not in off
    assert on["best_individual"] == off["best_individual"]
    assert on["best_fitness"] == off["best_fitness"]
    assert on["logbook"] == off["logbook"]
    assert len(on["eval_timings"]) == on["unique_evaluations"] <= on["evaluations"]
    for rec in on["eval_timings"]:
        assert all(rec[c] >= 0.0 for c in EVAL_COMPONENTS)
        parts = sum(rec[c] for c in EVAL_COMPONENTS)
        assert parts == pytest.approx(rec["total"], rel=1e-6, abs=1e-9)
    if not smote_in_fold:
        assert all(rec["smote"] < 0.01 for rec in on["eval_timings"])


def test_ga_timing_never_reads_or_writes_cache(
    tmp_path: Path,
    synthetic_train_data: tuple[pd.DataFrame, pd.Series],  # noqa: F811
    mini_cfg: dict[str, Any],  # noqa: F811
) -> None:
    """record_timing bypasses the GA cache even at full budget with caching on."""
    X, y = synthetic_train_data
    cfg = dict(mini_cfg)
    cfg["ga"] = dict(cfg["ga"], use_cache=True)
    cache_file = tmp_path / "ga_cache.json"

    run_ga("xgboost", X, y, cfg, cache_path=cache_file, record_timing=True)
    assert not cache_file.exists()

    # A real cache on disk is ignored (not reused, not overwritten).
    cached = run_ga("xgboost", X, y, cfg, cache_path=cache_file)
    assert cache_file.exists()
    before = cache_file.read_bytes()
    res = run_ga("xgboost", X, y, cfg, cache_path=cache_file, record_timing=True)
    assert res["cached"] is False
    assert "eval_timings" in res
    assert cache_file.read_bytes() == before
    assert res["best_fitness"] == cached["best_fitness"]


def test_stage_shares_sum_to_100() -> None:
    shares = stage_shares({"a": 1.0, "b": 3.0, "c": 0.0})
    assert sum(shares.values()) == pytest.approx(100.0)
    assert shares["b"] == pytest.approx(75.0)
    assert stage_shares({"a": 0.0}) == {"a": 0.0}


def test_summarise_eval_timings() -> None:
    recs = [
        {"params": {"C": 1.0}, "total": 1.0, "smote": 0.2, "fit": 0.6, "predict": 0.1, "score": 0.05, "other": 0.05},
        {"params": {"C": 2.0}, "total": 3.0, "smote": 0.2, "fit": 2.6, "predict": 0.1, "score": 0.05, "other": 0.05},
        {"params": {"C": 1.0}, "total": 2.0, "smote": 0.2, "fit": 1.6, "predict": 0.1, "score": 0.05, "other": 0.05},
    ]
    s = summarise_eval_timings(recs, full_evaluations=600)
    assert s["n_evaluations"] == 3
    assert s["mean_seconds"] == pytest.approx(2.0)
    assert s["median_seconds"] == pytest.approx(2.0)
    assert s["duplicate_evaluations"] == 1
    assert s["unique_param_sets"] == 2
    assert s["estimated_full_seconds"] == pytest.approx(1200.0)
    assert sum(s["component_share_pct"].values()) == pytest.approx(100.0)
    assert summarise_eval_timings([]) == {"n_evaluations": 0}


def test_stage_timer_accumulates() -> None:
    t = StageTimer()
    with t("a"):
        pass
    with t("a"):
        pass
    with t("b"):
        pass
    assert set(t.timings) == {"a", "b"}
    assert all(v >= 0.0 for v in t.timings.values())


def test_latest_result_picks_newest(tmp_path: Path) -> None:
    for ts, v in [("20260101_000000", 1), ("20261130_120000", 2)]:
        (tmp_path / f"phase2_0c_ga_b_svm_{ts}.json").write_text(json.dumps({"v": v}))
    (tmp_path / "phase2_0c_ga_b_svm_20261130_120000_logbook.csv").write_text("x")
    got = latest_result(tmp_path, "phase2_0c_ga_b_svm")
    assert got is not None and got["v"] == 2
    assert got["_source_file"] == "phase2_0c_ga_b_svm_20261130_120000.json"
    assert latest_result(tmp_path, "phase2_0c_ga_b_xgboost") is None


def test_format_markdown_renders_all_sections() -> None:
    comp = {c: 1.0 for c in EVAL_COMPONENTS}
    dm = {k: {"fit": 0.1, "predict": 0.01, "total": 0.11}
          for k in ("xgboost", "svm", "isolation_forest", "cart", "lof")}
    payload = {
        "timestamp_utc": "2026-12-01 00:00:00",
        "machine": machine_info(),
        "data_and_pso": {
            "timings": {"load_raw": 0.1, "pso_uncached": 30.0},
            "pso": {"evaluations": 1530, "seconds_per_evaluation": 0.02, "n_selected": 22,
                    "matches_committed_cache": True},
            "shapes": {"train_natural": [7209, 22], "train_smote": [12258, 22], "test": [1803, 22]},
        },
        "default_models": {"with_token": dm, "no_token": dm, "n_features": {"with_token": 22, "no_token": 26}},
        "ga": {"svm": {
            "population": 10, "generations": 2, "cv_folds": 5, "n_evaluations": 20,
            "mean_seconds": 2.0, "median_seconds": 1.5, "p95_seconds": 5.0,
            "component_share_pct": stage_shares(comp), "duplicate_evaluations": 0,
            "cpu_wall_ratio": 1.0, "estimated_full_seconds": 1258.0,
            "reference_run": {"elapsed_seconds": 1830.6},
        }},
        "svm_scaling": [{"params": "default", "C": 0.1, "gamma": 0.1, "rows": 3000,
                         "fit_seconds": 0.5, "support_vectors": 900}],
        "xgboost": {"tree_method": "hist", "n_jobs": None},
        "estimated_full_run": {"seconds": {"PSO": 30.0, "GA svm": 1258.0},
                               "share_pct": stage_shares({"PSO": 30.0, "GA svm": 1258.0})},
    }
    md = format_markdown(payload)
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert heading in md
    assert "**True**" in md and "21.0 min" in md
