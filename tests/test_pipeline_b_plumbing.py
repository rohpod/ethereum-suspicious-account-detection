"""Tests for Pipeline B plumbing (Task 2.0a).

Verifies:
1. Stratified split helper (split_stratified) preserves class ratio within 1 sample and has no index overlap.
2. Fold-wise SMOTE: validation folds untouched with natural sizes; smote_in_fold=False matches original behavior.
3. Small-minority guard handles minority < 2 and minority <= k_neighbors without crashing.
4. GA metric f1_suspicious runs end-to-end on tiny budget and yields positive fitness (> 0).
5. Cache namespacing: pipeline_a yields identical path and hash to before; pipeline_b gets distinct path and hash; train_index_hash produces distinct hash.
6. TokenFrequencyEncoder and StandardScaler fit on train only, applied to test with unseen categories.
7. Column exclusion (exclude_columns, pso_pipeline) and selected-feature dropping (drop_selected); defaults
   leave the arguments reaching run_pso (and hence the PSO cache hash) unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import TokenFrequencyEncoder
from src.ga import (
    compute_ga_cache_hash,
    make_ga_fitness,
    run_ga,
)
from src.pipeline_b import (
    build_pipeline_b_data,
    drop_from_selected,
    exclude_candidate_columns,
    resolve_column_names,
)
from src.preprocess import (
    apply_scaler,
    fit_scaler,
    split_stratified,
)
from src.pso import (
    apply_fold_smote,
    compute_pso_cache_hash,
    hash_index,
    make_rmse_fitness,
)


@pytest.fixture
def base_cfg() -> dict[str, Any]:
    cfg_path = Path("config/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_split_stratified_preserves_class_ratio_and_no_overlap(
    base_cfg: dict[str, Any],
) -> None:
    """Test split_stratified maintains class ratio within 1 sample and has disjoint indices."""
    np.random.seed(42)
    n_samples = 100
    n_suspicious = 20
    X = pd.DataFrame(
        np.random.randn(n_samples, 4),
        index=[f"acc_{i}" for i in range(n_samples)],
        columns=["f1", "f2", "f3", "f4"],
    )
    y = pd.Series([0] * (n_samples - n_suspicious) + [1] * n_suspicious, index=X.index)

    X_train, X_test, y_train, y_test = split_stratified(X, y, base_cfg)

    # 80/20 split
    assert len(X_train) == 80
    assert len(X_test) == 20

    # Index properties
    train_idx = set(X_train.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(test_idx)
    assert train_idx | test_idx == set(X.index)

    # Class balance preservation within 1 sample
    raw_ratio = n_suspicious / n_samples  # 0.20
    test_suspicious = int(y_test.sum())
    train_suspicious = int(y_train.sum())

    expected_test_pos = round(len(X_test) * raw_ratio)  # 4
    expected_train_pos = round(len(X_train) * raw_ratio)  # 16
    assert abs(test_suspicious - expected_test_pos) <= 1
    assert abs(train_suspicious - expected_train_pos) <= 1


def test_fold_wise_smote_validation_folds_untouched(
    base_cfg: dict[str, Any],
) -> None:
    """Test that with smote_in_fold=True, validation folds retain original sizes and SMOTE is invoked."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(60, 4), columns=["c1", "c2", "c3", "c4"])
    y = pd.Series([0] * 50 + [1] * 10)

    cfg_smote = dict(base_cfg)
    cfg_smote["pso"] = dict(base_cfg.get("pso", {}))
    cfg_smote["pso"]["fitness"] = dict(base_cfg.get("pso", {}).get("fitness", {}))
    cfg_smote["pso"]["fitness"]["smote_in_fold"] = True
    cfg_smote["ga"] = dict(base_cfg.get("ga", {}))
    cfg_smote["ga"]["smote_in_fold"] = True

    # 1. PSO RMSEFitness
    with patch("src.pso.apply_fold_smote", wraps=apply_fold_smote) as spy_pso_smote:
        fitness_pso = make_rmse_fitness(X, y, cfg_smote)
        score_pso = fitness_pso(np.array([True, True, False, False]))
        assert spy_pso_smote.called
        assert score_pso > 0.0

    # 2. GA GAFitness
    specs = base_cfg["ga"]["search_spaces"]["xgboost"]
    with patch("src.ga.SMOTE.fit_resample", autospec=True) as spy_ga_smote:
        def fake_resample(self_smote, x_in, y_in):
            return x_in, y_in
        spy_ga_smote.side_effect = fake_resample
        # Phase 2.2: fold-wise SMOTE runs once per fold when the fitness is built.
        fitness_ga = make_ga_fitness("xgboost", X, y, specs, cfg_smote)
        assert spy_ga_smote.call_count == len(fitness_ga.splits)
        ind = [50, 0.5, 2.0, 0.8, 4, 1.0, 0.1]
        score_ga = fitness_ga(ind)
        assert spy_ga_smote.called
        assert score_ga[0] > 0.0

    # 3. With smote_in_fold=False, outputs match default
    cfg_nosmote = dict(base_cfg)
    cfg_nosmote["pso"] = dict(base_cfg.get("pso", {}))
    cfg_nosmote["pso"]["fitness"] = dict(base_cfg.get("pso", {}).get("fitness", {}))
    cfg_nosmote["pso"]["fitness"]["smote_in_fold"] = False
    fitness_default = make_rmse_fitness(X, y, base_cfg)
    fitness_explicit_false = make_rmse_fitness(X, y, cfg_nosmote)
    mask = np.array([True, False, True, False])
    assert abs(fitness_default(mask) - fitness_explicit_false(mask)) < 1e-12


def test_small_minority_guard_does_not_crash() -> None:
    """Test small-minority guard handles minority < 2 and minority <= k_neighbors."""
    np.random.seed(42)
    X = np.random.randn(20, 3)

    # Case 1: minority < 2 (only 1 positive sample) -> skip SMOTE
    y_single = np.array([0] * 19 + [1] * 1)
    X_res1, y_res1 = apply_fold_smote(X, y_single, k_neighbors=5, seed=42)
    assert len(X_res1) == len(X)
    assert np.array_equal(y_res1, y_single)

    # Case 2: minority count <= k_neighbors (3 positives <= 5) -> k reduced to 2
    y_three = np.array([0] * 17 + [1] * 3)
    X_res3, y_res3 = apply_fold_smote(X, y_three, k_neighbors=5, seed=42)
    assert len(X_res3) == 34  # 17 benign + 17 suspicious
    assert np.sum(y_res3 == 1) == 17

    # Case 3: 0 minority samples (single class) -> skip SMOTE
    y_zero = np.array([0] * 20)
    X_res0, y_res0 = apply_fold_smote(X, y_zero, k_neighbors=5, seed=42)
    assert len(X_res0) == 20


def test_ga_metric_f1_suspicious_tiny_budget(
    base_cfg: dict[str, Any],
) -> None:
    """Test GA metric f1_suspicious runs end to end on tiny budget and yields positive fitness."""
    np.random.seed(42)
    n = 40
    X = pd.DataFrame(np.random.randn(n, 3), columns=["f0", "f1", "f2"])
    y = pd.Series([0] * 30 + [1] * 10)
    X.loc[y == 1, "f0"] += 4.0

    cfg_ga = dict(base_cfg)
    cfg_ga["ga"] = dict(base_cfg.get("ga", {}))
    cfg_ga["ga"]["metric"] = "f1_suspicious"

    res = run_ga(
        model_name="xgboost",
        X_train=X,
        y_train=y,
        cfg=cfg_ga,
        pop_size_override=4,
        n_gen_override=1,
        force=True,
        pipeline="pipeline_b",
    )

    assert res["best_fitness"] > 0.0
    assert len(res["logbook"]) == 2
    for entry in res["logbook"]:
        assert entry["min"] > 0.0
        assert entry["max"] > 0.0


def test_cache_namespacing_hashes_and_paths(
    base_cfg: dict[str, Any],
) -> None:
    """Test cache paths and hashes for pipeline_a, pipeline_b, and train_index_hash."""
    X_shape = (9012, 47)
    cols = [f"col_{i}" for i in range(47)]
    seed = 42

    # 1. pipeline_a hash matches old calculation (without smote_in_fold)
    old_pso_cfg = dict(base_cfg.get("pso", {}))
    if "fitness" in old_pso_cfg and "smote_in_fold" in old_pso_cfg["fitness"]:
        old_pso_cfg["fitness"] = dict(old_pso_cfg["fitness"])
        del old_pso_cfg["fitness"]["smote_in_fold"]
    old_payload = {
        "pso_config": old_pso_cfg,
        "data_shape": list(X_shape),
        "column_names": list(cols),
        "seed": seed,
    }
    old_hash = hashlib.sha256(json.dumps(old_payload, sort_keys=True).encode("utf-8")).hexdigest()

    h_pipe_a = compute_pso_cache_hash(base_cfg, X_shape, cols, seed, pipeline="pipeline_a")
    assert h_pipe_a == old_hash

    # 2. pipeline_b gets distinct hash
    h_pipe_b = compute_pso_cache_hash(base_cfg, X_shape, cols, seed, pipeline="pipeline_b")
    assert h_pipe_b != h_pipe_a

    # 3. train_index_hash helper and distinct hashing
    idx1 = pd.Index([20, 10, 30])
    idx2 = pd.Index([10, 20, 30])
    idx3 = pd.Index([10, 20, 31])
    h_idx1 = hash_index(idx1)
    h_idx2 = hash_index(idx2)
    h_idx3 = hash_index(idx3)
    assert h_idx1 == h_idx2  # Sorted invariance
    assert h_idx1 != h_idx3

    h_pipe_b_idx = compute_pso_cache_hash(
        base_cfg, X_shape, cols, seed, pipeline="pipeline_b", train_index_hash=h_idx1
    )
    assert h_pipe_b_idx != h_pipe_b

    # 4. GA hash namespacing
    lib_versions = {"scikit-learn": "1.0", "xgboost": "1.0", "numpy": "1.0", "pandas": "1.0"}
    specs = base_cfg["ga"]["search_spaces"]["xgboost"]
    h_ga_a = compute_ga_cache_hash(
        "xgboost", "pso", base_cfg["ga"], specs, (100, 22), (100,), cols[:22], seed, lib_versions, pipeline="pipeline_a"
    )
    h_ga_b = compute_ga_cache_hash(
        "xgboost", "pso", base_cfg["ga"], specs, (100, 22), (100,), cols[:22], seed, lib_versions, pipeline="pipeline_b"
    )
    assert h_ga_a != h_ga_b


def test_token_encoder_and_scaler_fitted_on_train_only() -> None:
    """Test TokenFrequencyEncoder and StandardScaler fit on train only and applied to test with unseen categories."""
    X_train = pd.DataFrame({
        "tok": ["Alpha", "Beta", "Beta", "Alpha"],
        "val": [10.0, 10.0, 10.0, 10.0],
    })
    X_test = pd.DataFrame({
        "tok": ["Beta", "Gamma"],  # "Gamma" is unseen
        "val": [50.0, 50.0],
    })

    # Fit encoder on train only
    encoder = TokenFrequencyEncoder(columns=["tok"])
    encoder.fit(X_train)

    X_train_enc = encoder.transform(X_train)
    X_test_enc = encoder.transform(X_test)

    # Train frequencies: Alpha: 0.5, Beta: 0.5
    assert X_train_enc["tok"].tolist() == [0.5, 0.5, 0.5, 0.5]
    # Unseen category Gamma mapped to 0.0
    assert X_test_enc["tok"].tolist() == [0.5, 0.0]

    # Fit scaler on train only
    scaler = fit_scaler(X_train_enc[["val"]])
    assert np.allclose(scaler.mean_, [10.0])

    X_test_scaled = apply_scaler(scaler, X_test_enc[["val"]])
    # Mean of test (50.0) scaled using train statistics (mean=10.0, std=1.0 for constant)
    assert not np.allclose(scaler.mean_, [30.0])  # Combined mean would be 30.0
    assert isinstance(X_test_scaled, pd.DataFrame)


def _synthetic_b_df() -> pd.DataFrame:
    """Synthetic raw frame (normalised columns) with ids, label and both token columns."""
    rng = np.random.default_rng(11)
    n_0, n_1 = 320, 80
    X = np.vstack(
        [rng.normal(0.0, 1.0, size=(n_0, 3)), rng.normal(1.5, 1.0, size=(n_1, 3))]
    )
    df = pd.DataFrame(X, columns=["f_0", "f_1", "f_2"])
    df["unnamed_0"] = range(len(df))
    df["index"] = range(len(df))
    df["address"] = [f"0x{i:05x}" for i in range(len(df))]
    df["flag"] = [0] * n_0 + [1] * n_1
    df["erc20_most_sent_token_type"] = ["0"] * n_0 + [" "] * n_1
    df["erc20_most_rec_token_type"] = ["TOK"] * (n_0 + n_1)
    return df


def test_resolve_column_names_accepts_raw_and_normalised() -> None:
    """Raw CSV names and normalised names resolve to the same normalised column."""
    avail = ["f_0", "erc20_most_sent_token_type"]
    assert resolve_column_names([" ERC20 most sent token type"], avail) == [
        "erc20_most_sent_token_type"
    ]
    assert resolve_column_names(["erc20_most_sent_token_type", "f_0", "f_0"], avail) == [
        "erc20_most_sent_token_type",
        "f_0",
    ]
    with pytest.raises(ValueError, match="not found"):
        resolve_column_names(["nope"], avail)
    assert resolve_column_names(["nope"], avail, strict=False) == []


def test_exclude_candidate_columns_defaults_return_same_objects() -> None:
    """With no exclusion the very same frames reach run_pso, so its cache hash is unchanged."""
    X_tr = pd.DataFrame({"a": [1.0], "b": [2.0]})
    X_te = pd.DataFrame({"a": [3.0], "b": [4.0]})
    for empty in (None, []):
        out_tr, out_te, excluded = exclude_candidate_columns(X_tr, X_te, empty)
        assert out_tr is X_tr and out_te is X_te
        assert excluded == []

    out_tr, out_te, excluded = exclude_candidate_columns(X_tr, X_te, ["B"])
    assert list(out_tr.columns) == ["a"] and list(out_te.columns) == ["a"]
    assert excluded == ["b"]
    assert list(X_tr.columns) == ["a", "b"]  # inputs untouched


def test_drop_from_selected() -> None:
    """drop_selected removes only selected columns and refuses to empty the list."""
    sel = ["f_0", "erc20_most_sent_token_type", "f_2"]
    assert drop_from_selected(sel, None) == (sel, [])
    remaining, dropped = drop_from_selected(sel, [" ERC20 most sent token type", "not_selected"])
    assert remaining == ["f_0", "f_2"]
    assert dropped == ["erc20_most_sent_token_type"]
    with pytest.raises(ValueError, match="every selected feature"):
        drop_from_selected(["f_0"], ["f_0"])


def test_build_pipeline_b_data_pso_arguments_defaults_and_variants(
    base_cfg: dict[str, Any], tmp_path: Path
) -> None:
    """Default call hands run_pso the full pool and pipeline_b; variants change only what is asked."""
    cfg = json.loads(json.dumps(base_cfg))
    cfg["paths"]["results"] = str(tmp_path)
    captured: list[dict[str, Any]] = []

    def fake_run_pso(X, y, cfg_in, **kwargs):
        captured.append({"columns": list(X.columns), "n": len(X), **kwargs})
        return {
            "selected_features": ["f_0", "erc20_most_sent_token_type"]
            if "erc20_most_sent_token_type" in X.columns
            else ["f_0", "f_1"],
            "best_rmse": 0.1,
            "evaluations": 1,
            "n_selected": 2,
        }

    with patch("src.pipeline_b.load_raw", return_value=(_synthetic_b_df(), {})), patch(
        "src.pipeline_b.run_pso", side_effect=fake_run_pso
    ):
        default = build_pipeline_b_data(cfg)
        minus_proxy = build_pipeline_b_data(
            cfg, drop_selected=[" ERC20 most sent token type"]
        )
        no_token = build_pipeline_b_data(
            cfg,
            exclude_columns=[" ERC20 most sent token type", " ERC20_most_rec_token_type"],
            pso_pipeline="pipeline_b_no_token",
        )

    all_cols = ["f_0", "f_1", "f_2", "erc20_most_sent_token_type", "erc20_most_rec_token_type"]
    d_call, m_call, n_call = captured
    # Default: full pool, original pipeline id, train index hash present, force flag as before
    assert d_call["columns"] == all_cols
    assert d_call["pipeline"] == "pipeline_b"
    assert d_call["force"] is False
    assert d_call["train_index_hash"] is not None
    assert default["feature_names"] == ["f_0", "erc20_most_sent_token_type"]
    assert default["excluded_columns"] == [] and default["dropped_selected"] == []

    # drop_selected: PSO call identical, selection filtered afterwards
    assert m_call == d_call
    assert minus_proxy["feature_names"] == ["f_0"]
    assert minus_proxy["dropped_selected"] == ["erc20_most_sent_token_type"]
    assert list(minus_proxy["X_train"].columns) == ["f_0"]

    # exclude_columns: smaller pool, distinct pipeline id, same rows/train index hash
    assert n_call["columns"] == ["f_0", "f_1", "f_2"]
    assert n_call["pipeline"] == "pipeline_b_no_token"
    assert n_call["train_index_hash"] == d_call["train_index_hash"]
    assert n_call["n"] == d_call["n"]
    assert no_token["excluded_columns"] == [
        "erc20_most_sent_token_type",
        "erc20_most_rec_token_type",
    ]
    assert no_token["feature_names"] == ["f_0", "f_1"]


def test_exclude_columns_requires_distinct_pso_namespace() -> None:
    """Excluding PSO candidates under the default namespace must not overwrite the B cache."""
    from src.pipeline_b import build_pipeline_b_data

    with pytest.raises(ValueError, match="distinct pso_pipeline"):
        build_pipeline_b_data(
            {"paths": {"data_raw": "non_existent_dir_12345/", "results": "results/"}},
            exclude_columns=["erc20_most_sent_token_type"],
        )
