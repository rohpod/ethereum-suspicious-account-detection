"""Tests for the Elliptic external test (src/elliptic.py) on small synthetic data."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

import src.elliptic as ell


def _write_synthetic(tmp_path: Path, n: int = 600, seed: int = 0) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    tx = np.arange(1000, 1000 + n)
    steps = rng.integers(1, 50, size=n)
    feats = rng.normal(size=(n, 165))
    cls = rng.choice(["1", "2", "unknown"], size=n, p=[0.2, 0.6, 0.2])
    # make illicit rows separable on the first feature
    feats[cls == "1", 0] += 3.0
    feat_df = pd.DataFrame(np.column_stack([tx, steps, feats]))
    feat_df[0] = feat_df[0].astype(np.int64)
    feat_df[1] = feat_df[1].astype(np.int64)
    fpath = tmp_path / "features.csv"
    cpath = tmp_path / "classes.csv"
    feat_df.to_csv(fpath, header=False, index=False)
    pd.DataFrame({"txId": tx, "class": cls}).to_csv(cpath, index=False)
    return fpath, cpath


@pytest.fixture
def cfg(tmp_path: Path) -> dict[str, Any]:
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c = copy.deepcopy(c)
    c["paths"]["results"] = str(tmp_path / "results")
    c["elliptic"]["pso_subsample"] = 200
    c["elliptic"]["bootstrap_resamples"] = 50
    c["pso"]["swarm_size"] = 3
    c["pso"]["iterations"] = 2
    c["ga"]["population"] = 4
    c["ga"]["generations"] = 1
    c["ga"]["n_workers"] = 1
    return c


def test_loader_label_mapping(tmp_path: Path, cfg: dict[str, Any]) -> None:
    fpath, cpath = _write_synthetic(tmp_path)
    df, report = ell.load_elliptic(cfg, fpath, cpath)
    classes = pd.read_csv(cpath, dtype={"class": str}).set_index("txId")["class"]
    assert "unknown" not in set(classes.loc[df.index])
    assert set(df["y"].unique()) <= {0, 1}
    assert (df["y"] == (classes.loc[df.index] == "1").astype(int)).all()
    assert report["illicit"] == int((classes == "1").sum())
    assert report["licit"] == int((classes == "2").sum())
    assert len(ell.feature_columns()) == 165
    assert "time_step" in df.columns and "time_step" not in ell.feature_columns()


def test_temporal_split_no_time_overlap(tmp_path: Path, cfg: dict[str, Any]) -> None:
    fpath, cpath = _write_synthetic(tmp_path)
    df, _ = ell.load_elliptic(cfg, fpath, cpath)
    train, test = ell.split_temporal(df, 34)
    assert train["time_step"].max() <= 34 < test["time_step"].min()
    assert not set(train.index) & set(test.index)
    assert len(train) + len(test) == len(df)


def test_random_split_stratified_disjoint(tmp_path: Path, cfg: dict[str, Any]) -> None:
    fpath, cpath = _write_synthetic(tmp_path)
    df, _ = ell.load_elliptic(cfg, fpath, cpath)
    train, test = ell.split_random(df, 0.2, 42)
    assert not set(train.index) & set(test.index)
    assert abs(test["y"].mean() - df["y"].mean()) < 0.02


def test_bootstrap_and_per_step() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    p = np.array([1, 0, 0, 1, 1, 0, 0, 1])
    ci = ell.bootstrap_f1(y, p, 200, 42)
    assert 0.0 <= ci["ci_low"] <= ci["ci_high"] <= 1.0
    assert ci == ell.bootstrap_f1(y, p, 200, 42)
    rows = ell.f1_by_time_step(y, p, np.array([1, 1, 1, 1, 2, 2, 2, 2]))
    assert [r["time_step"] for r in rows] == [1, 2]
    assert rows[1]["f1"] == 1.0
    assert sum(r["n"] for r in rows) == 8


def test_no_test_rows_in_pso_or_ga_and_scaler_train_only(
    tmp_path: Path, cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    fpath, cpath = _write_synthetic(tmp_path)
    df, _ = ell.load_elliptic(cfg, fpath, cpath)
    seen: dict[str, Any] = {}

    real_pso, real_ga, real_fit_scaler = ell.run_pso, ell.run_ga, ell.fit_scaler

    def spy_pso(X, y, c, **kw):
        seen["pso_index"] = set(X.index)
        seen["pso_pipeline"] = kw["pipeline"]
        return real_pso(X, y, c, **kw)

    def spy_ga(**kw):
        seen["ga_index"] = set(kw["X_train"].index)
        seen["ga_pipeline"] = kw["pipeline"]
        seen["ga_cfg"] = kw["cfg"]["ga"]
        return real_ga(**kw)

    def spy_fit_scaler(X):
        seen["scaler_index"] = set(X.index)
        return real_fit_scaler(X)

    monkeypatch.setattr(ell, "run_pso", spy_pso)
    monkeypatch.setattr(ell, "run_ga", spy_ga)
    monkeypatch.setattr(ell, "fit_scaler", spy_fit_scaler)

    for split in ("temporal", "random"):
        train, test = ell.make_split(df, split, cfg)
        res = ell.run_split(df, split, cfg)
        test_idx = set(test.index)
        assert seen["scaler_index"] == set(train.index)
        assert not seen["pso_index"] & test_idx
        assert seen["pso_index"] <= set(train.index)
        assert seen["ga_index"] == set(train.index)
        assert seen["pso_pipeline"] == seen["ga_pipeline"] == f"elliptic_{split}"
        assert seen["ga_cfg"]["smote_in_fold"] is True
        assert seen["ga_cfg"]["metric"] == "f1_suspicious"
        for arm in ell.ARMS:
            m = res["arms"][arm]["metrics"]
            assert m["n_test"] == len(test)
            assert m["tp"] + m["fn"] == int(test["y"].sum())
        assert ("f1_by_time_step" in res["arms"]["xgb_all"]) == (split == "temporal")

    payload = {"data_report": {"rows_labelled": len(df), "illicit": 1, "licit": 1,
                               "n_features": 165, "time_steps": [1, 49]},
               "splits": {"random": res}}
    assert "Random split" in ell.render_markdown(payload)
    # caches went to the temporary results dir only
    assert (Path(cfg["paths"]["results"]) / "cache" / "pso_elliptic_random.json").exists()
