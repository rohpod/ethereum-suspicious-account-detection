"""Unit tests for master benchmark table aggregation and validation (Phase 1.8).

All tests use synthetic mock results data in tmp_path; no raw dataset required.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.benchmark import (
    REQUIRED_RESULT_PATTERNS,
    build_benchmark_rows,
    extract_model_metrics,
    extract_split_diagnostics,
    find_latest_file,
    generate_benchmark,
    get_class_count,
    load_all_prerequisite_results,
    paper_orientation_metrics,
    perform_cross_model_checks,
    select_ga_result,
)


def _create_mock_metric(
    n_test: int = 3065,
    tn: int = 1530,
    fp: int = 0,
    fn: int = 10,
    tp: int = 1525,
    acc: float = 0.9967,
) -> dict:
    """Helper to create a consistent mock metric dictionary."""
    return {
        "n_test": n_test,
        "class_counts": {0: tn + fp, 1: fn + tp},
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "mae": 1.0 - acc,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "f1": 2.0 * tp / (2.0 * tp + fp + fn),
        "roc_auc": 0.999,
        "pr_auc": 0.999,
    }


def _create_mock_suite(tmp_path: Path) -> dict[str, Path]:
    """Helper to populate tmp_path with valid mock result files for all 5 prerequisites."""
    cfg_snapshot = {"seed": 42}
    files = {}

    # 1. Phase 1.5 defaults
    m15 = _create_mock_metric()
    p15_payload = {
        "timestamp": "20261004_031101",
        "config": cfg_snapshot,
        "results": {
            "feature_sets": {
                "pso": {
                    "feature_count": 22,
                    "split_report": {
                        "train_rows": 12259,
                        "test_rows": 3065,
                        "test_class_counts": {0: 1530, 1: 1535},
                        "synthetic_test_count": 1245,
                        "synthetic_test_ratio": 1245 / 3065,
                    },
                    "models": {
                        "xgboost": {"metrics": m15},
                        "svm": {"metrics": m15},
                        "isolation_forest": {"metrics": m15},
                    },
                },
                "table2": {
                    "feature_count": 14,
                    "split_report": {
                        "train_rows": 12259,
                        "test_rows": 3065,
                        "test_class_counts": {0: 1530, 1: 1535},
                        "synthetic_test_count": 1245,
                        "synthetic_test_ratio": 1245 / 3065,
                    },
                    "models": {
                        "xgboost": {"metrics": m15},
                        "svm": {"metrics": m15},
                        "isolation_forest": {"metrics": m15},
                    },
                },
            }
        },
    }
    f15 = tmp_path / "phase1_5_pipeline_a_defaults_20261004_031101.json"
    with open(f15, "w") as f:
        json.dump(p15_payload, f)
    files["phase1_5_defaults"] = f15

    # 2. Phase 1.6 GA XGBoost
    f16_xgb = tmp_path / "phase1_6_ga_xgboost_20261004_034834.json"
    with open(f16_xgb, "w") as f:
        json.dump({"timestamp": "20261004_034834", "test_metrics": _create_mock_metric()}, f)
    files["phase1_6_ga_xgboost"] = f16_xgb

    # 3. Phase 1.6 GA SVM
    f16_svm = tmp_path / "phase1_6_ga_svm_20261004_042747.json"
    with open(f16_svm, "w") as f:
        json.dump({"timestamp": "20261004_042747", "test_metrics": _create_mock_metric()}, f)
    files["phase1_6_ga_svm"] = f16_svm

    # 4. Phase 1.6 GA IF
    f16_if = tmp_path / "phase1_6_ga_isolation_forest_20261004_035452.json"
    with open(f16_if, "w") as f:
        json.dump({"timestamp": "20261004_035452", "test_metrics": _create_mock_metric()}, f)
    files["phase1_6_ga_isolation_forest"] = f16_if

    # 5. Phase 1.7 Baselines
    p17_payload = {
        "timestamp": "20261004_050000",
        "results": {
            "feature_sets": {
                "pso": {
                    "models": {
                        "cart": {"metrics": _create_mock_metric()},
                        "lof": {"metrics": _create_mock_metric()},
                    }
                },
                "table2": {
                    "models": {
                        "cart": {"metrics": _create_mock_metric()},
                        "lof": {"metrics": _create_mock_metric()},
                    }
                },
            }
        },
    }
    f17 = tmp_path / "phase1_7_baselines_20261004_050000.json"
    with open(f17, "w") as f:
        json.dump(p17_payload, f)
    files["phase1_7_baselines"] = f17

    return files


def test_find_latest_file(tmp_path: Path) -> None:
    """Verify find_latest_file picks the lexicographically latest timestamp."""
    p1 = tmp_path / "test_run_20260101_000000.json"
    p2 = tmp_path / "test_run_20260102_000000.json"
    p1.touch()
    p2.touch()

    latest = find_latest_file(tmp_path, "test_run_*.json")
    assert latest == p2


def test_find_latest_file_missing_raises_error(tmp_path: Path) -> None:
    """Verify find_latest_file raises FileNotFoundError with descriptive message."""
    with pytest.raises(FileNotFoundError, match="Missing required result file"):
        find_latest_file(tmp_path, "nonexistent_pattern_*.json")


def test_load_all_prerequisite_results_detects_missing(tmp_path: Path) -> None:
    """Verify load_all_prerequisite_results raises if any of the 5 files is absent."""
    # Create 4 of 5 files
    _create_mock_suite(tmp_path)
    (tmp_path / "phase1_7_baselines_20261004_050000.json").unlink()

    import re

    with pytest.raises(FileNotFoundError, match=re.escape(REQUIRED_RESULT_PATTERNS["phase1_7_baselines"])):
        load_all_prerequisite_results(tmp_path)


def test_cross_model_checks_pass_and_detect_inconsistency() -> None:
    """Verify perform_cross_model_checks validates consistent totals and detects injected errors."""
    m_valid = _create_mock_metric(n_test=3065, tn=1530, fp=0, fn=10, tp=1525, acc=3055/3065)
    metrics_dict = {
        "m1": m_valid,
        "m2": m_valid,
    }
    checks_pass = perform_cross_model_checks(metrics_dict, expected_n_test=3065)
    assert all(c["passed"] for c in checks_pass)

    # Injected inconsistency: different class balance (pos total 1510 != 1535)
    m_inconsistent = _create_mock_metric(n_test=3065, tn=1530, fp=25, fn=10, tp=1500, acc=3030/3065)
    metrics_inconsistent = {
        "m1": m_valid,
        "m2": m_inconsistent,
    }
    checks_fail = perform_cross_model_checks(metrics_inconsistent, expected_n_test=3065)
    has_failed = any(not c["passed"] for c in checks_fail)
    assert has_failed


def test_generate_benchmark_creates_outputs(tmp_path: Path) -> None:
    """Verify generate_benchmark creates valid JSON, CSV, and MD artifacts."""
    _create_mock_suite(tmp_path)

    cfg = {
        "paths": {"results": str(tmp_path)},
        "paper_results": {
            "default": {"xgboost": {"accuracy": 0.975, "f1": 0.975, "auc": 0.97}},
            "ga": {"xgboost": {"accuracy": 0.992, "f1": 0.992, "auc": 0.99}},
            "table10": {"cart": {"accuracy": 0.810}, "lof": {"accuracy": 0.949}},
        },
    }

    result = generate_benchmark(cfg=cfg, results_dir=tmp_path)

    # Output paths exist
    assert result["out_json"].exists()
    assert result["out_csv"].exists()
    assert result["out_md"].exists()

    # JSON content validation
    with open(result["out_json"], "r") as f:
        json_data = json.load(f)
    assert "timestamp" in json_data
    assert "diagnostics" in json_data
    assert "consistency_checks" in json_data
    assert len(json_data["rows"]) == 9

    # CSV validation
    with open(result["out_csv"], "r") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 9
    for r in reader:
        assert r["pipeline_b"] == "not yet run"
        assert r["optimised"] == "not yet run"

    # Markdown validation
    with open(result["out_md"], "r") as f:
        md_text = f.read()
    assert "# Master Benchmark: Paper vs Pipeline A (Phase 1.8)" in md_text
    assert "40.62%" in md_text
    assert "| Model |" in md_text
    assert "Table 10 Baseline Observations" in md_text


def _write_ga_file(
    path: Path,
    feature_set: str,
    timestamp: str,
    metric: dict,
) -> None:
    """Write a minimal GA result file with a feature_set and timestamp payload."""
    with open(path, "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "feature_set": feature_set,
                "test_metrics": metric,
            },
            f,
        )


def _add_table2_ga_files(tmp_path: Path) -> None:
    """Add a Table 2 GA result for every model, newer than all PSO files."""
    t2_metric = _create_mock_metric(tn=1500, fp=30, fn=40, tp=1495, acc=0.9772)
    for model in ["xgboost", "svm", "isolation_forest"]:
        _write_ga_file(
            tmp_path / f"phase1_6_ga_{model}_table2_20261105_120000.json",
            "table2",
            "20261105_120000",
            t2_metric,
        )


def _test_cfg(tmp_path: Path) -> dict:
    return {
        "paths": {"results": str(tmp_path)},
        "paper_results": {
            "default": {
                "xgboost": {"accuracy": 0.975, "precision": 0.97, "recall": 0.98, "f1": 0.975, "auc": 0.97},
            },
            "ga": {"xgboost": {"accuracy": 0.992, "f1": 0.992, "auc": 0.99}},
            "table10": {"cart": {"accuracy": 0.810}, "lof": {"accuracy": 0.949}},
        },
    }


def test_select_ga_result_by_feature_set_and_timestamp(tmp_path: Path) -> None:
    """Selection uses payload feature_set and JSON timestamp, not filename order."""
    legacy = tmp_path / "phase1_6_ga_xgboost_20261004_034834.json"
    newer_pso = tmp_path / "phase1_6_ga_xgboost_pso_20261105_100000.json"
    table2 = tmp_path / "phase1_6_ga_xgboost_table2_20261106_100000.json"
    # Filename sorts last but its payload timestamp is the oldest PSO run.
    stale_name = tmp_path / "phase1_6_ga_xgboost_zzz_20261004_034834.json"
    _write_ga_file(legacy, "pso", "20261004_034834", _create_mock_metric())
    _write_ga_file(newer_pso, "pso", "20261105_100000", _create_mock_metric(fn=5, tp=1530))
    _write_ga_file(table2, "table2", "20261106_100000", _create_mock_metric(fn=20, tp=1515))
    _write_ga_file(stale_name, "pso", "20260101_000000", _create_mock_metric())

    pso_sel = select_ga_result(tmp_path, "xgboost", "pso")
    assert pso_sel is not None
    assert pso_sel[1] == newer_pso

    t2_sel = select_ga_result(tmp_path, "xgboost", "table2")
    assert t2_sel is not None
    assert t2_sel[1] == table2
    assert t2_sel[0]["feature_set"] == "table2"

    assert select_ga_result(tmp_path, "svm", "pso") is None


def test_load_prereqs_pso_required_table2_optional(tmp_path: Path) -> None:
    """PSO GA keys keep their names, Table 2 keys appear only when files exist."""
    _create_mock_suite(tmp_path)
    data, paths = load_all_prerequisite_results(tmp_path)
    assert "phase1_6_ga_xgboost" in data
    assert "phase1_6_ga_xgboost_table2" not in data

    _add_table2_ga_files(tmp_path)
    data, paths = load_all_prerequisite_results(tmp_path)
    for model in ["xgboost", "svm", "isolation_forest"]:
        assert data[f"phase1_6_ga_{model}"].get("feature_set", "pso") == "pso"
        assert data[f"phase1_6_ga_{model}_table2"]["feature_set"] == "table2"
        assert "table2" in paths[f"phase1_6_ga_{model}_table2"].name
        assert "table2" not in paths[f"phase1_6_ga_{model}"].name


def test_pso_ga_missing_raises_when_only_table2_exists(tmp_path: Path) -> None:
    """A Table 2 GA file must not satisfy the required PSO GA input."""
    _create_mock_suite(tmp_path)
    (tmp_path / "phase1_6_ga_svm_20261004_042747.json").unlink()
    _write_ga_file(
        tmp_path / "phase1_6_ga_svm_table2_20261105_120000.json",
        "table2",
        "20261105_120000",
        _create_mock_metric(),
    )
    with pytest.raises(FileNotFoundError, match="phase1_6_ga_svm"):
        load_all_prerequisite_results(tmp_path)


def test_table2_ga_metrics_populated_only_when_present(tmp_path: Path) -> None:
    """GA rows fill table2 columns from Table 2 runs, otherwise stay None."""
    _create_mock_suite(tmp_path)
    cfg = _test_cfg(tmp_path)

    prereqs, _ = load_all_prerequisite_results(tmp_path)
    rows = {r["id"]: r for r in build_benchmark_rows(cfg, prereqs)}
    assert rows["xgboost_ga"]["pipeline_a_table2_accuracy"] is None
    assert rows["svm_ga"]["pipeline_a_table2_f1"] is None
    assert "xgboost_ga_table2" not in extract_model_metrics(prereqs)

    _add_table2_ga_files(tmp_path)
    prereqs, _ = load_all_prerequisite_results(tmp_path)
    rows = {r["id"]: r for r in build_benchmark_rows(cfg, prereqs)}
    for rid in ["xgboost_ga", "svm_ga", "isolation_forest_ga"]:
        assert rows[rid]["pipeline_a_table2_accuracy"] == pytest.approx(0.9772)
        assert rows[rid]["pipeline_a_table2_paper_orient_precision"] is not None
    metrics = extract_model_metrics(prereqs)
    assert {"xgboost_ga_table2", "svm_ga_table2", "isolation_forest_ga_table2"} <= set(metrics)

    # PSO columns are unaffected by the Table 2 runs
    assert rows["xgboost_ga"]["pipeline_a_pso_accuracy"] == pytest.approx(0.9967)


def test_generate_benchmark_records_table2_inputs_and_renders(tmp_path: Path) -> None:
    """generate_benchmark lists Table 2 GA inputs and renders both readings."""
    _create_mock_suite(tmp_path)
    md_without = generate_benchmark(cfg=_test_cfg(tmp_path), results_dir=tmp_path)["out_md"].read_text()
    assert "not eval" in md_without

    _add_table2_ga_files(tmp_path)
    result = generate_benchmark(cfg=_test_cfg(tmp_path), results_dir=tmp_path)
    assert "phase1_6_ga_xgboost_table2" in result["input_files"]
    md = result["out_md"].read_text()
    assert "Paper-orientation reading" in md
    assert "Suspicious-class reading" in md
    assert "not eval" not in md


def test_paper_orientation_values_on_known_matrix() -> None:
    """Paper precision is our benign recall, paper recall our benign precision."""
    metric = _create_mock_metric(tn=1529, fp=1, fn=9, tp=1526)
    po = paper_orientation_metrics(metric)
    assert po["precision"] == pytest.approx(1529 / 1530)
    assert po["recall"] == pytest.approx(1529 / 1538)
    expected_f1 = 2 * po["precision"] * po["recall"] / (po["precision"] + po["recall"])
    assert po["f1"] == pytest.approx(expected_f1)

    assert paper_orientation_metrics(None) == {"precision": None, "recall": None, "f1": None}


@pytest.mark.parametrize(
    ("paper_cells", "reported"),
    [
        # (tp, fp, tn, fn) as printed in Tables 8-9, then reported precision/recall/f1
        ((1498, 46, 1491, 30), (0.97, 0.98, 0.975)),
        ((1275, 269, 1008, 513), (0.826, 0.713, 0.765)),
        ((1531, 13, 1510, 11), (0.992, 0.993, 0.992)),
    ],
)
def test_paper_orientation_reproduces_paper_tables(
    paper_cells: tuple[int, int, int, int],
    reported: tuple[float, float, float],
) -> None:
    """Feeding the paper's printed cells back through the mapping reproduces Tables 8-9.

    The paper's printed [[TP, FP], [FN, TN]] is sklearn's [[TN, FP], [FN, TP]],
    so our tn is the paper's tp and our tp is the paper's tn.
    """
    p_tp, p_fp, p_tn, p_fn = paper_cells
    ours = _create_mock_metric(tn=p_tp, fp=p_fp, fn=p_fn, tp=p_tn)
    po = paper_orientation_metrics(ours)
    assert po["precision"] == pytest.approx(reported[0], abs=1.5e-3)
    assert po["recall"] == pytest.approx(reported[1], abs=1.5e-3)
    assert po["f1"] == pytest.approx(reported[2], abs=1.5e-3)


def test_benchmark_rows_carry_paper_orientation_and_deltas(tmp_path: Path) -> None:
    """Rows add paper-orientation columns and PSO-minus-paper deltas, keeping old keys."""
    _create_mock_suite(tmp_path)
    prereqs, _ = load_all_prerequisite_results(tmp_path)
    rows = {r["id"]: r for r in build_benchmark_rows(_test_cfg(tmp_path), prereqs)}
    row = rows["xgboost_default"]
    # mock metric: tn=1530, fp=0, fn=10, tp=1525 -> paper precision 1.0, recall 1530/1540
    assert row["pipeline_a_pso_paper_orient_precision"] == pytest.approx(1.0)
    assert row["pipeline_a_pso_paper_orient_recall"] == pytest.approx(1530 / 1540)
    assert row["delta_paper_orient_precision"] == pytest.approx(1.0 - 0.97)
    assert row["delta_paper_orient_recall"] == pytest.approx(1530 / 1540 - 0.98)
    assert row["delta_paper_orient_f1"] is not None
    for legacy_key in ["id", "paper_accuracy", "pipeline_a_pso_accuracy", "delta_accuracy"]:
        assert legacy_key in row
    # Rows without paper precision give no orientation delta
    assert rows["cart_baseline"]["delta_paper_orient_precision"] is None


def test_string_keyed_class_counts_are_read(tmp_path: Path) -> None:
    """JSON string keys (as written to disk) are honoured, with no 1530 fallback."""
    assert get_class_count({"0": 111, "1": 222}, 0) == 111
    assert get_class_count({0: 111, 1: 222}, 1) == 222
    with pytest.raises(ValueError, match="label 1"):
        get_class_count({"0": 5}, 1)

    _create_mock_suite(tmp_path)
    p15 = tmp_path / "phase1_5_pipeline_a_defaults_20261004_031101.json"
    payload = json.loads(p15.read_text())
    split = payload["results"]["feature_sets"]["pso"]["split_report"]
    split["test_class_counts"] = {"0": 1000, "1": 2065}
    p15.write_text(json.dumps(payload))

    result = generate_benchmark(cfg=_test_cfg(tmp_path), results_dir=tmp_path)
    diag = result["diagnostics"]
    assert diag["test_benign_rows"] == 1000
    assert diag["test_suspicious_rows"] == 2065
    assert diag["majority_class_accuracy"] == pytest.approx(1000 / 3065)


def test_missing_split_report_or_counts_raise(tmp_path: Path) -> None:
    """No hard-coded fallbacks: missing split report or class counts raise ValueError."""
    with pytest.raises(ValueError, match="split_report"):
        extract_split_diagnostics({"phase1_5_defaults": {"results": {"feature_sets": {"pso": {}}}}})

    _create_mock_suite(tmp_path)
    p15 = tmp_path / "phase1_5_pipeline_a_defaults_20261004_031101.json"
    payload = json.loads(p15.read_text())
    del payload["results"]["feature_sets"]["pso"]["split_report"]["test_class_counts"]
    p15.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="test_class_counts"):
        generate_benchmark(cfg=_test_cfg(tmp_path), results_dir=tmp_path)


def test_expected_n_test_comes_from_split_report(tmp_path: Path) -> None:
    """The n_test consistency check uses the split report, not a literal 3065."""
    _create_mock_suite(tmp_path)
    p15 = tmp_path / "phase1_5_pipeline_a_defaults_20261004_031101.json"
    payload = json.loads(p15.read_text())
    payload["results"]["feature_sets"]["pso"]["split_report"]["test_rows"] = 2000
    p15.write_text(json.dumps(payload))
    result = generate_benchmark(cfg=_test_cfg(tmp_path), results_dir=tmp_path)
    assert result["diagnostics"]["test_rows"] == 2000
    count_check = next(c for c in result["consistency_checks"] if c["name"] == "test_counts_match_expected")
    assert not count_check["passed"]
