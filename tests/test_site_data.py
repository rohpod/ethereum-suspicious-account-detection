"""Demo-site data builder (src/site_data.py) on small synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from xgboost import XGBClassifier

from src.site_data import (
    FEATURE_LABELS,
    build_account_records,
    build_summary,
    find_addresses,
    outcome_of,
    write_json,
)

REQUIRED = {"id", "score", "verdict", "truth", "outcome", "base", "margin", "top", "rest", "n_rest"}
FEATS = [
    "avg_val_received", "total_ether_received", "erc20_uniq_rec_addr",
    "unique_received_from_addresses", "min_val_sent", "avg_val_sent", "total_ether_sent",
]


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, len(FEATS))), columns=FEATS, index=rng.permutation(1000)[:n])
    y = pd.Series((X.iloc[:, 0] + 0.5 * X.iloc[:, 2] + rng.normal(scale=0.5, size=n) > 0.8).astype(int),
                  index=X.index)
    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(X.iloc[:200], y.iloc[:200])
    X_test, y_test = X.iloc[200:], y.iloc[200:]
    scores = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    raw = X_test * 10 + 3  # stand-in for unscaled values
    recs = build_account_records(model, X_test, y_test, scores, pred, raw_X=raw)
    return model, X_test, y_test, scores, pred, raw, recs


def test_every_record_has_required_fields(synthetic) -> None:
    _, X_test, y_test, _scores, pred, _, recs = synthetic
    assert len(recs) == len(X_test)
    for r in recs:
        assert REQUIRED <= set(r)
        assert r["verdict"] in {"suspicious", "benign"}
        assert r["truth"] in {"suspicious", "benign"}
        assert r["outcome"] in {"correct", "false_alarm", "missed"}
        assert 0.0 <= r["score"] <= 1.0
        assert len(r["top"]) == 5 and r["n_rest"] == len(FEATS) - 5
        assert all(set(t) == {"f", "v", "c"} and t["f"] in FEATS for t in r["top"])
    assert [r["truth"] == "suspicious" for r in recs] == list(np.asarray(y_test) == 1)
    assert [r["verdict"] == "suspicious" for r in recs] == list(np.asarray(pred) == 1)


def test_contributions_sum_to_margin(synthetic) -> None:
    model, X_test, *_, recs = synthetic
    margin = model.get_booster().predict(xgb.DMatrix(X_test), output_margin=True)
    for r, m in zip(recs, margin):
        total = r["base"] + sum(t["c"] for t in r["top"]) + r["rest"]
        assert total == pytest.approx(float(m), abs=1e-3)
        assert r["margin"] == pytest.approx(float(m), abs=1e-4)


def test_score_matches_margin(synthetic) -> None:
    *_, recs = synthetic
    for r in recs:
        assert r["score"] == pytest.approx(1 / (1 + np.exp(-r["margin"])), abs=1e-3)


def test_top_contributions_sorted_and_use_raw_values(synthetic) -> None:
    *_, raw, recs = synthetic
    r0 = recs[0]
    mags = [abs(t["c"]) for t in r0["top"]]
    assert mags == sorted(mags, reverse=True)
    for t in r0["top"]:
        assert t["v"] == pytest.approx(raw.iloc[0][t["f"]], rel=1e-3)


def test_ids_are_anonymous_and_no_addresses(synthetic, tmp_path: Path) -> None:
    *_, recs = synthetic
    assert recs[0]["id"] == "Test account #0001"
    assert len({r["id"] for r in recs}) == len(recs)
    out = tmp_path / "accounts.json"
    write_json(out, {"accounts": recs})
    text = out.read_text(encoding="utf-8")
    assert find_addresses(text) == []
    assert "address" not in json.loads(text)["accounts"][0]


def test_write_json_refuses_addresses(tmp_path: Path) -> None:
    addr = "0x" + "ab" * 20
    assert find_addresses(f"x {addr} y") == [addr]
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"note": addr})


def test_outcome_of() -> None:
    assert outcome_of(1, 1) == "correct" and outcome_of(0, 0) == "correct"
    assert outcome_of(0, 1) == "false_alarm"
    assert outcome_of(1, 0) == "missed"


def test_feature_labels_cover_known_columns() -> None:
    assert all(lbl and desc for lbl, desc in FEATURE_LABELS.values())
    assert len(FEATURE_LABELS) == 47


def test_summary_reads_committed_results() -> None:
    if not list(Path("results").glob("phase2_3_accuracy_*.json")):
        pytest.skip("no committed results")
    s = build_summary("results/")
    assert s["test_set"]["n"] == s["test_set"]["benign"] + s["test_set"]["suspicious"]
    assert {v["model"] for v in s["variants"]} == {"XGBoost", "SVM", "Isolation Forest"}
    assert 0 < s["headline"]["f1"] <= 1
    assert s["speed"]["after_min"] < s["speed"]["before_min"]
    assert find_addresses(json.dumps(s)) == []
