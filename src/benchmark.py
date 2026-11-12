"""Benchmark aggregation, master comparison table, and cross-model consistency checks (Phase 1.8).

Reference:
- El-Attar et al., "An Optimized Framework for Detecting Suspicious Accounts
  in the Ethereum Blockchain Network", Cryptography 2025, 9, 63.
  Section 5 (Experimental Results)
  Tables 8-9 (Baseline and GA metrics & confusion matrices)
  Table 10 (Comparison with existing methods on Ethereum dataset)
  Equations 13-14 (precision and recall as applied to the Tables 8-9 cells)
  PLAN.md Phase 1.8: Master benchmark table comparing paper vs Pipeline A (PSO and Table 2).

Paper orientation: the paper's Tables 8-9 print scikit-learn's confusion matrix
[[TN, FP], [FN, TP]] under the labels [[TP, FP], [FN, TN]], so its "precision"
(Eq. 14) is our benign-class recall and its "recall" (Eq. 13) is our
benign-class precision. Besides the suspicious-class columns, every row also
carries ``*_paper_orient_*`` columns computed with ``paper_layout_check`` on the
swapped cells so values are comparable with Tables 8-9 like for like.

This module strictly reads existing results JSON files and runs NO ML models.
Outputs written:
- results/phase1_8_benchmark_<timestamp>.json
- results/phase1_8_benchmark_<timestamp>.csv
- results/phase1_8_benchmark_<timestamp>.md
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.evaluate import check_consistency, paper_layout_check

REQUIRED_RESULT_PATTERNS = {
    "phase1_5_defaults": "phase1_5_pipeline_a_defaults_*.json",
    "phase1_6_ga_xgboost": "phase1_6_ga_xgboost_*.json",
    "phase1_6_ga_svm": "phase1_6_ga_svm_*.json",
    "phase1_6_ga_isolation_forest": "phase1_6_ga_isolation_forest_*.json",
    "phase1_7_baselines": "phase1_7_baselines_*.json",
}

GA_MODELS = ("xgboost", "svm", "isolation_forest")
LEGACY_GA_FEATURE_SET = "pso"
TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")


def find_latest_file(results_dir: Path, pattern: str) -> Path:
    """Find the most recent file matching pattern in results_dir.

    Args:
        results_dir: Results directory.
        pattern: Glob pattern.

    Returns:
        Path to most recent matching file.

    Raises:
        FileNotFoundError: If no file matches the pattern.
    """
    matches = sorted(results_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Missing required result file matching pattern '{pattern}' in {results_dir}. "
            "All prerequisite phases (1.5, 1.6 XGBoost/SVM/IF, 1.7) must be completed first."
        )
    return matches[-1]


def select_ga_result(
    results_dir: Path,
    model: str,
    feature_set: str,
) -> tuple[dict[str, Any], Path] | None:
    """Select the latest Phase 1.6 GA result for a model and feature set.

    The filename glob ``phase1_6_ga_<model>_*.json`` matches legacy files (no
    feature set in the name) and newer ``..._<feature_set>_<ts>.json`` files, so
    the choice is made on the JSON payload: only files whose ``feature_set``
    field equals ``feature_set`` qualify (a missing field is read as the legacy
    default "pso"). The latest is chosen by the JSON ``timestamp`` field
    (YYYYMMDD_HHMMSS), falling back to the timestamp in the filename, then to
    the filename itself.

    Args:
        results_dir: Directory containing result files.
        model: Model name ('xgboost', 'svm' or 'isolation_forest').
        feature_set: Target feature set ('pso' or 'table2').

    Returns:
        Tuple of (parsed JSON, path), or None if no file matches.
    """
    candidates: list[tuple[str, str, dict[str, Any], Path]] = []
    for path in results_dir.glob(f"phase1_6_ga_{model}_*.json"):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        file_fset = str(payload.get("feature_set", LEGACY_GA_FEATURE_SET)).strip().lower()
        if file_fset != feature_set:
            continue
        ts = payload.get("timestamp")
        if not ts:
            m = TIMESTAMP_RE.search(path.stem)
            ts = m.group(1) if m else ""
        candidates.append((str(ts), path.name, payload, path))

    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[0], c[1]))
    _, _, payload, path = candidates[-1]
    return payload, path


def load_all_prerequisite_results(
    results_dir: Path,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load and parse all prerequisite JSON result files.

    GA results are selected by payload ``feature_set`` (see
    ``select_ga_result``). The PSO-feature GA runs are required and keep the keys
    ``phase1_6_ga_<model>``; optional Table 2 GA runs are added under
    ``phase1_6_ga_<model>_table2`` only when present.

    Args:
        results_dir: Path to directory containing results.

    Returns:
        tuple of (data_dict, file_paths_dict):
            - data_dict: Dict mapping prerequisite key to parsed JSON contents.
            - file_paths_dict: Dict mapping prerequisite key to source file Path
              (records exactly which files were used).

    Raises:
        FileNotFoundError: If any required result file is missing.
    """
    data: dict[str, Any] = {}
    paths: dict[str, Path] = {}

    for key, pattern in REQUIRED_RESULT_PATTERNS.items():
        if key.startswith("phase1_6_ga_"):
            model = key[len("phase1_6_ga_"):]
            selected = select_ga_result(results_dir, model, "pso")
            if selected is None:
                raise FileNotFoundError(
                    f"Missing required result file matching pattern '{pattern}' "
                    f"with payload feature_set='pso' in {results_dir}. "
                    "All prerequisite phases (1.5, 1.6 XGBoost/SVM/IF, 1.7) must be completed first."
                )
            data[key], paths[key] = selected
            continue
        found_path = find_latest_file(results_dir, pattern)
        paths[key] = found_path
        with open(found_path, "r", encoding="utf-8") as f:
            data[key] = json.load(f)

    for model in GA_MODELS:
        selected = select_ga_result(results_dir, model, "table2")
        if selected is not None:
            data[f"phase1_6_ga_{model}_table2"], paths[f"phase1_6_ga_{model}_table2"] = selected

    return data, paths


def get_class_count(counts: dict[Any, Any], label: int) -> int:
    """Read a class count whose key may be an int or a string (JSON round trip).

    Args:
        counts: Mapping such as ``{"0": 1530, "1": 1535}`` or ``{0: 1530, 1: 1535}``.
        label: Class label (0 or 1).

    Returns:
        The count for the class.

    Raises:
        ValueError: If the class is absent from ``counts``.
    """
    for key in (label, str(label)):
        if key in counts:
            return int(counts[key])
    raise ValueError(f"Class count for label {label} missing from {counts!r}.")


def extract_split_diagnostics(prereqs: dict[str, Any]) -> dict[str, Any]:
    """Build test-set diagnostics from the Phase 1.5 PSO split report.

    No defaults are applied: every field must be present in the stored report.

    Args:
        prereqs: Loaded prerequisite results.

    Returns:
        Diagnostics dict (train/test rows, class counts, synthetic share and
        the always-benign accuracy).

    Raises:
        ValueError: If the split report or any required field is missing.
    """
    p15_data = prereqs["phase1_5_defaults"]
    results = p15_data.get("results", {})
    split_rep = results.get("feature_sets", results).get("pso", {}).get("split_report")
    if not split_rep:
        raise ValueError(
            "Phase 1.5 result has no 'pso' split_report; cannot derive test-set diagnostics."
        )
    required = [
        "train_rows",
        "test_rows",
        "test_class_counts",
        "synthetic_test_count",
        "synthetic_test_ratio",
    ]
    missing = [k for k in required if k not in split_rep]
    if missing:
        raise ValueError(f"Phase 1.5 split_report missing required fields: {missing}")

    test_rows = int(split_rep["test_rows"])
    benign = get_class_count(split_rep["test_class_counts"], 0)
    suspicious = get_class_count(split_rep["test_class_counts"], 1)
    return {
        "train_rows": int(split_rep["train_rows"]),
        "test_rows": test_rows,
        "test_benign_rows": benign,
        "test_suspicious_rows": suspicious,
        "synthetic_test_count": split_rep["synthetic_test_count"],
        "synthetic_test_ratio": split_rep["synthetic_test_ratio"],
        "majority_class_accuracy": float(benign / test_rows),
    }


def extract_model_metrics(
    prereqs: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Extract model metrics across all evaluated models on Pipeline A test set.

    Returns a flat dictionary mapping model evaluation keys to metric dicts:
    - 'xgboost_default_pso'
    - 'xgboost_default_table2'
    - 'svm_default_pso'
    - 'svm_default_table2'
    - 'isolation_forest_default_pso'
    - 'isolation_forest_default_table2'
    - 'xgboost_ga_pso'
    - 'svm_ga_pso'
    - 'isolation_forest_ga_pso'
    - '<model>_ga_table2' (only when a Table 2 GA run is present)
    - 'cart_baseline_pso'
    - 'cart_baseline_table2'
    - 'lof_baseline_pso'
    - 'lof_baseline_table2'

    Args:
        prereqs: Loaded results data dictionary.

    Returns:
        dict of model evaluation keys to metric dicts.
    """
    p15 = prereqs["phase1_5_defaults"].get("results", {}).get(
        "feature_sets", prereqs["phase1_5_defaults"].get("results", {})
    )
    p17 = prereqs["phase1_7_baselines"].get("results", {}).get(
        "feature_sets", prereqs["phase1_7_baselines"].get("results", {})
    )

    extracted: dict[str, dict[str, Any]] = {}

    # Phase 1.5 defaults
    for fset in ["pso", "table2"]:
        if fset in p15 and "models" in p15[fset]:
            m_dict = p15[fset]["models"]
            if "xgboost" in m_dict:
                extracted[f"xgboost_default_{fset}"] = m_dict["xgboost"]["metrics"]
            if "svm" in m_dict:
                extracted[f"svm_default_{fset}"] = m_dict["svm"]["metrics"]
            if "isolation_forest" in m_dict:
                extracted[f"isolation_forest_default_{fset}"] = m_dict["isolation_forest"]["metrics"]

    # Phase 1.6 GA models (evaluated on PSO feature set)
    extracted["xgboost_ga_pso"] = prereqs["phase1_6_ga_xgboost"]["test_metrics"]
    extracted["svm_ga_pso"] = prereqs["phase1_6_ga_svm"]["test_metrics"]
    extracted["isolation_forest_ga_pso"] = prereqs["phase1_6_ga_isolation_forest"]["test_metrics"]
    for model in GA_MODELS:
        t2 = prereqs.get(f"phase1_6_ga_{model}_table2")
        if t2 is not None and t2.get("test_metrics") is not None:
            extracted[f"{model}_ga_table2"] = t2["test_metrics"]

    # Phase 1.7 baselines
    for fset in ["pso", "table2"]:
        if fset in p17 and "models" in p17[fset]:
            m_dict = p17[fset]["models"]
            if "cart" in m_dict:
                extracted[f"cart_baseline_{fset}"] = m_dict["cart"]["metrics"]
            if "lof" in m_dict:
                extracted[f"lof_baseline_{fset}"] = m_dict["lof"]["metrics"]

    return extracted


def perform_cross_model_checks(
    model_metrics: dict[str, dict[str, Any]],
    expected_n_test: int = 3065,
) -> list[dict[str, Any]]:
    """Run cross-model consistency checks across all test evaluations.

    Verifies:
    1. Every model evaluated on Pipeline A has identical positive (TP+FN) and negative (FP+TN) totals.
    2. Every model's recomputed accuracy matches its reported accuracy within tolerance.
    3. Every model's n_test matches expected_n_test (taken from the split report).

    Args:
        model_metrics: Dictionary of model keys to metric dicts.
        expected_n_test: Expected test set count (paper Section 4.2.5: 3,065).

    Returns:
        List of consistency check result records.
    """
    return check_consistency(
        model_metrics,
        expected_counts={"n_test": expected_n_test},
    )


def compute_metric_deltas(
    actual_metrics: dict[str, Any] | None,
    paper_reference: dict[str, Any] | None,
) -> dict[str, float | None]:
    """Compute difference (actual - paper) for standard classification metrics.

    Args:
        actual_metrics: Computed metrics dictionary or None.
        paper_reference: Paper metrics dictionary or None.

    Returns:
        dict of metric deltas.
    """
    keys = ["accuracy", "precision", "recall", "f1", "mae"]
    deltas: dict[str, float | None] = {}
    if not actual_metrics or not paper_reference:
        for k in keys + ["auc"]:
            deltas[k] = None
        return deltas

    for k in keys:
        if k in paper_reference and actual_metrics.get(k) is not None:
            deltas[k] = float(actual_metrics[k] - paper_reference[k])
        else:
            deltas[k] = None

    if "auc" in paper_reference and actual_metrics.get("roc_auc") is not None:
        deltas["auc"] = float(actual_metrics["roc_auc"] - paper_reference["auc"])
    else:
        deltas["auc"] = None

    return deltas


def paper_orientation_metrics(
    metrics: dict[str, Any] | None,
) -> dict[str, float | None]:
    """Recompute precision, recall and F1 as the paper's Tables 8-9 define them.

    The paper prints sklearn's [[TN, FP], [FN, TP]] as [[TP, FP], [FN, TN]], so
    its Eq. 14 precision equals our benign recall and its Eq. 13 recall equals
    our benign precision. This swaps TN and TP before calling
    ``paper_layout_check``.

    Args:
        metrics: Metric dict with ``tn``, ``fp``, ``fn`` and ``tp`` cells, or None.

    Returns:
        dict with ``precision``, ``recall`` and ``f1`` (None when cells are absent).
    """
    empty: dict[str, float | None] = {"precision": None, "recall": None, "f1": None}
    if not metrics or any(metrics.get(k) is None for k in ("tn", "fp", "fn", "tp")):
        return empty
    computed = paper_layout_check(
        tp=int(metrics["tn"]),
        fp=int(metrics["fp"]),
        tn=int(metrics["tp"]),
        fn=int(metrics["fn"]),
    )["computed_metrics"]
    return {k: float(computed[k]) for k in ("precision", "recall", "f1")}


def build_benchmark_rows(
    cfg: dict[str, Any],
    prereqs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Assemble rows for the master benchmark table.

    Rows:
    1. XGBoost (default) - Table 8
    2. XGBoost (GA) - Table 9 / Table 10
    3. SVM (default) - Table 8
    4. SVM (GA) - Table 9
    5. Isolation Forest (default) - Table 8
    6. Isolation Forest (GA) - Table 9
    7. CART - Table 10 (Saxena et al. [14])
    8. LOF - Table 10 (Fangfang et al. [12])
    9. XGBoost (Alarab et al. [16]) - Table 10

    GA rows take their Table 2 columns from optional Table 2 GA runs (None,
    rendered "not eval", when absent). Every row also carries paper-orientation
    precision, recall and F1 (Tables 8-9, Eq. 13-14) alongside the
    suspicious-class values.

    Args:
        cfg: Configuration dictionary.
        prereqs: Loaded prerequisite results dictionary.

    Returns:
        list of row dictionaries.
    """
    paper_defaults = cfg.get("paper_results", {}).get("default", {})
    paper_ga = cfg.get("paper_results", {}).get("ga", {})
    paper_t10 = cfg.get("paper_results", {}).get("table10", {})

    p15 = prereqs["phase1_5_defaults"].get("results", {}).get(
        "feature_sets", prereqs["phase1_5_defaults"].get("results", {})
    )
    p17 = prereqs["phase1_7_baselines"].get("results", {}).get(
        "feature_sets", prereqs["phase1_7_baselines"].get("results", {})
    )

    def get_ga_t2(model: str) -> dict[str, Any] | None:
        return (prereqs.get(f"phase1_6_ga_{model}_table2") or {}).get("test_metrics")

    # Helper getters
    def get_p15(model: str, fset: str) -> dict[str, Any] | None:
        return (
            p15.get(fset, {})
            .get("models", {})
            .get(model, {})
            .get("metrics")
        )

    def get_p17(model: str, fset: str) -> dict[str, Any] | None:
        return (
            p17.get(fset, {})
            .get("models", {})
            .get(model, {})
            .get("metrics")
        )

    # Definitions of all master table entries
    specs: list[dict[str, Any]] = [
        {
            "id": "xgboost_default",
            "model": "XGBoost",
            "stage": "Default",
            "paper_ref": "Table 8",
            "paper": paper_defaults.get("xgboost", {}),
            "pso_metrics": get_p15("xgboost", "pso"),
            "table2_metrics": get_p15("xgboost", "table2"),
        },
        {
            "id": "xgboost_ga",
            "model": "XGBoost",
            "stage": "GA Tuned",
            "paper_ref": "Table 9 & 10 (Proposed Framework)",
            "paper": paper_ga.get("xgboost", {}),
            "pso_metrics": prereqs["phase1_6_ga_xgboost"].get("test_metrics"),
            "table2_metrics": get_ga_t2("xgboost"),
        },
        {
            "id": "svm_default",
            "model": "SVM",
            "stage": "Default",
            "paper_ref": "Table 8",
            "paper": paper_defaults.get("svm", {}),
            "pso_metrics": get_p15("svm", "pso"),
            "table2_metrics": get_p15("svm", "table2"),
        },
        {
            "id": "svm_ga",
            "model": "SVM",
            "stage": "GA Tuned",
            "paper_ref": "Table 9",
            "paper": paper_ga.get("svm", {}),
            "pso_metrics": prereqs["phase1_6_ga_svm"].get("test_metrics"),
            "table2_metrics": get_ga_t2("svm"),
        },
        {
            "id": "isolation_forest_default",
            "model": "Isolation Forest",
            "stage": "Default",
            "paper_ref": "Table 8",
            "paper": paper_defaults.get("isolation_forest", {}),
            "pso_metrics": get_p15("isolation_forest", "pso"),
            "table2_metrics": get_p15("isolation_forest", "table2"),
        },
        {
            "id": "isolation_forest_ga",
            "model": "Isolation Forest",
            "stage": "GA Tuned",
            "paper_ref": "Table 9",
            "paper": paper_ga.get("isolation_forest", {}),
            "pso_metrics": prereqs["phase1_6_ga_isolation_forest"].get("test_metrics"),
            "table2_metrics": get_ga_t2("isolation_forest"),
        },
        {
            "id": "cart_baseline",
            "model": "CART",
            "stage": "Baseline",
            "paper_ref": "Table 10 (Saxena et al. [14])",
            "paper": paper_t10.get("cart", {}),
            "pso_metrics": get_p17("cart", "pso"),
            "table2_metrics": get_p17("cart", "table2"),
        },
        {
            "id": "lof_baseline",
            "model": "LOF",
            "stage": "Baseline",
            "paper_ref": "Table 10 (Fangfang et al. [12])",
            "paper": paper_t10.get("lof", {}),
            "pso_metrics": get_p17("lof", "pso"),
            "table2_metrics": get_p17("lof", "table2"),
        },
        {
            "id": "xgboost_table10",
            "model": "XGBoost",
            "stage": "Baseline (reused)",
            "paper_ref": "Table 10 (Alarab et al. [16])",
            "paper": paper_t10.get("xgboost_default", {}),
            "pso_metrics": get_p15("xgboost", "pso"),
            "table2_metrics": get_p15("xgboost", "table2"),
        },
    ]

    rows: list[dict[str, Any]] = []
    for spec in specs:
        p_paper = spec["paper"]
        p_pso = spec["pso_metrics"]
        p_t2 = spec["table2_metrics"]
        deltas = compute_metric_deltas(p_pso, p_paper)
        po_pso = paper_orientation_metrics(p_pso)
        po_t2 = paper_orientation_metrics(p_t2)
        po_deltas = {
            k: (
                float(po_pso[k] - p_paper[k])
                if po_pso[k] is not None and p_paper.get(k) is not None
                else None
            )
            for k in ("precision", "recall", "f1")
        }

        row = {
            "id": spec["id"],
            "model": spec["model"],
            "stage": spec["stage"],
            "paper_reference": spec["paper_ref"],
            # Paper metrics
            "paper_accuracy": p_paper.get("accuracy"),
            "paper_precision": p_paper.get("precision"),
            "paper_recall": p_paper.get("recall"),
            "paper_f1": p_paper.get("f1"),
            "paper_auc": p_paper.get("auc"),
            "paper_mae": p_paper.get("mae"),
            # Pipeline A (PSO)
            "pipeline_a_pso_accuracy": p_pso.get("accuracy") if p_pso else None,
            "pipeline_a_pso_precision": p_pso.get("precision") if p_pso else None,
            "pipeline_a_pso_recall": p_pso.get("recall") if p_pso else None,
            "pipeline_a_pso_f1": p_pso.get("f1") if p_pso else None,
            "pipeline_a_pso_auc": p_pso.get("roc_auc") if p_pso else None,
            "pipeline_a_pso_mae": p_pso.get("mae") if p_pso else None,
            # Pipeline A (Table 2)
            "pipeline_a_table2_accuracy": p_t2.get("accuracy") if p_t2 else None,
            "pipeline_a_table2_precision": p_t2.get("precision") if p_t2 else None,
            "pipeline_a_table2_recall": p_t2.get("recall") if p_t2 else None,
            "pipeline_a_table2_f1": p_t2.get("f1") if p_t2 else None,
            "pipeline_a_table2_auc": p_t2.get("roc_auc") if p_t2 else None,
            "pipeline_a_table2_mae": p_t2.get("mae") if p_t2 else None,
            # Deltas (PSO vs Paper)
            "delta_accuracy": deltas.get("accuracy"),
            "delta_precision": deltas.get("precision"),
            "delta_recall": deltas.get("recall"),
            "delta_f1": deltas.get("f1"),
            "delta_auc": deltas.get("auc"),
            "delta_mae": deltas.get("mae"),
            # Paper orientation (Tables 8-9 label sklearn's [[TN, FP], [FN, TP]]
            # as [[TP, FP], [FN, TN]]): paper precision = our benign recall,
            # paper recall = our benign precision.
            "pipeline_a_pso_paper_orient_precision": po_pso["precision"],
            "pipeline_a_pso_paper_orient_recall": po_pso["recall"],
            "pipeline_a_pso_paper_orient_f1": po_pso["f1"],
            "pipeline_a_table2_paper_orient_precision": po_t2["precision"],
            "pipeline_a_table2_paper_orient_recall": po_t2["recall"],
            "pipeline_a_table2_paper_orient_f1": po_t2["f1"],
            "delta_paper_orient_precision": po_deltas["precision"],
            "delta_paper_orient_recall": po_deltas["recall"],
            "delta_paper_orient_f1": po_deltas["f1"],
            # Future phases
            "pipeline_b": "not yet run",
            "optimised": "not yet run",
        }
        rows.append(row)

    return rows


def format_markdown_table(
    rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    consistency_checks: list[dict[str, Any]],
    input_files: dict[str, Path],
) -> str:
    """Format benchmark results into comprehensive GitHub markdown.

    Args:
        rows: Benchmark row dictionaries.
        diagnostics: Pipeline diagnostic metadata.
        consistency_checks: Cross-model consistency check results.
        input_files: Mapping of input result file names.

    Returns:
        Formatted markdown string.
    """

    def fmt_num(val: Any, decimals: int = 4) -> str:
        if val is None:
            return "—"
        if isinstance(val, (int, float)):
            return f"{val:.{decimals}f}"
        return str(val)

    def fmt_delta(val: Any) -> str:
        if val is None:
            return "—"
        if isinstance(val, (int, float)):
            return f"{val:+.4f}"
        return str(val)

    lines: list[str] = []
    lines.append("# Master Benchmark: Paper vs Pipeline A (Phase 1.8)")
    lines.append("")
    lines.append(
        "Comprehensive reproduction benchmark comparing El-Attar et al. (2025) "
        "published results against Pipeline A across all baseline and GA-tuned models."
    )
    lines.append("")

    # Diagnostics box
    lines.append("## 1. Test Set Diagnostics & Integrity")
    lines.append("")
    lines.append(f"- **Test Set Total Rows**: {diagnostics['test_rows']}")
    lines.append(
        f"- **Class Distribution**: {diagnostics['test_benign_rows']} Benign (0) / "
        f"{diagnostics['test_suspicious_rows']} Suspicious (1)"
    )
    lines.append(
        f"- **Synthetic Test Accounts (SMOTE leakage)**: "
        f"{diagnostics['synthetic_test_count']} / {diagnostics['test_rows']} "
        f"({diagnostics['synthetic_test_ratio']*100:.2f}%)"
    )
    lines.append(
        f"- **Majority Class (Always-Benign) Accuracy Baseline**: "
        f"{diagnostics['majority_class_accuracy']:.5f}"
    )
    lines.append("")

    # Master Table
    lines.append("## 2. Master Benchmark Table")
    lines.append("")
    headers = [
        "Model",
        "Stage",
        "Paper Ref",
        "Paper Acc",
        "A (PSO) Acc",
        "A (T2) Acc",
        "Δ Acc",
        "Paper F1",
        "A (PSO) F1",
        "A (T2) F1",
        "Δ F1",
        "Paper AUC",
        "A (PSO) AUC",
        "A (T2) AUC",
        "Pipeline B",
        "Optimised",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in rows:
        row_cells = [
            r["model"],
            r["stage"],
            r["paper_reference"],
            fmt_num(r["paper_accuracy"], 3),
            fmt_num(r["pipeline_a_pso_accuracy"], 4),
            fmt_num(r["pipeline_a_table2_accuracy"], 4) if r["pipeline_a_table2_accuracy"] is not None else "not eval",
            fmt_delta(r["delta_accuracy"]),
            fmt_num(r["paper_f1"], 3),
            fmt_num(r["pipeline_a_pso_f1"], 4),
            fmt_num(r["pipeline_a_table2_f1"], 4) if r["pipeline_a_table2_f1"] is not None else "not eval",
            fmt_delta(r["delta_f1"]),
            fmt_num(r["paper_auc"], 3),
            fmt_num(r["pipeline_a_pso_auc"], 4),
            fmt_num(r["pipeline_a_table2_auc"], 4) if r["pipeline_a_table2_auc"] is not None else "not eval",
            r["pipeline_b"],
            r["optimised"],
        ]
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")

    # Detailed Metrics Table (Precision, Recall, MAE)
    lines.append("## 3. Detailed Precision, Recall, and MAE Breakdown")
    lines.append("")
    lines.append(
        "Two readings are shown. **3a** uses the suspicious class (1) as positive. "
        "**3b** uses the paper's orientation: Tables 8-9 label sklearn's [[TN, FP], [FN, TP]] "
        "as [[TP, FP], [FN, TN]], so the paper's precision is our benign recall and its recall "
        "is our benign precision (Eq. 13-14)."
    )
    lines.append("")
    lines.append("### 3a. Suspicious-class reading")
    lines.append("")
    det_headers = [
        "Model",
        "Stage",
        "Paper Prec",
        "A (PSO) Prec",
        "Paper Rec",
        "A (PSO) Rec",
        "Paper MAE",
        "A (PSO) MAE",
    ]
    lines.append("| " + " | ".join(det_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(det_headers)) + " |")
    for r in rows:
        det_cells = [
            r["model"],
            r["stage"],
            fmt_num(r["paper_precision"], 3),
            fmt_num(r["pipeline_a_pso_precision"], 4),
            fmt_num(r["paper_recall"], 3),
            fmt_num(r["pipeline_a_pso_recall"], 4),
            fmt_num(r["paper_mae"], 3),
            fmt_num(r["pipeline_a_pso_mae"], 4),
        ]
        lines.append("| " + " | ".join(det_cells) + " |")

    lines.append("")
    lines.append("### 3b. Paper-orientation reading")
    lines.append("")
    po_headers = [
        "Model",
        "Stage",
        "Paper Prec",
        "A (PSO) Prec",
        "Δ Prec",
        "A (T2) Prec",
        "Paper Rec",
        "A (PSO) Rec",
        "Δ Rec",
        "A (T2) Rec",
        "Paper F1",
        "A (PSO) F1",
        "Δ F1",
        "A (T2) F1",
    ]
    lines.append("| " + " | ".join(po_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(po_headers)) + " |")
    for r in rows:
        po_cells = [
            r["model"],
            r["stage"],
            fmt_num(r["paper_precision"], 3),
            fmt_num(r["pipeline_a_pso_paper_orient_precision"], 4),
            fmt_delta(r["delta_paper_orient_precision"]),
            fmt_num(r["pipeline_a_table2_paper_orient_precision"], 4),
            fmt_num(r["paper_recall"], 3),
            fmt_num(r["pipeline_a_pso_paper_orient_recall"], 4),
            fmt_delta(r["delta_paper_orient_recall"]),
            fmt_num(r["pipeline_a_table2_paper_orient_recall"], 4),
            fmt_num(r["paper_f1"], 3),
            fmt_num(r["pipeline_a_pso_paper_orient_f1"], 4),
            fmt_delta(r["delta_paper_orient_f1"]),
            fmt_num(r["pipeline_a_table2_paper_orient_f1"], 4),
        ]
        lines.append("| " + " | ".join(po_cells) + " |")

    lines.append("")

    # Cross-Model Consistency Checks
    lines.append("## 4. Cross-Model Consistency Checks")
    lines.append("")
    for chk in consistency_checks:
        status_icon = "PASSED" if chk["passed"] else "FAILED"
        lines.append(f"- **[{status_icon}]** `{chk['name']}`: {chk['detail']}")

    lines.append("")

    # Table 10 Baseline Notes
    lines.append("## 5. Table 10 Baseline Observations & Paper Anomalies")
    lines.append("")
    lines.append(
        "1. **Attribution to external works**: Table 10 attributes LOF to Fangfang et al. [12], "
        "CART to Saxena et al. [14], and XGBoost to Alarab et al. [16]. However, the paper reports "
        "evaluating these methods directly on the same Ethereum dataset."
    )
    lines.append(
        "2. **XGBoost baseline identity**: The Alarab et al. XGBoost baseline in Table 10 has metrics "
        "(Acc 0.975, Prec 0.970, Rec 0.980, F1 0.975, AUC 0.97) that exactly match the paper's own default "
        "XGBoost baseline in Table 8."
    )
    lines.append(
        "3. **MAE inconsistencies in paper Table 10**: For CART, paper Table 10 reports Accuracy = 0.810 "
        "and MAE = 0.22 (whereas 1 - Accuracy = 0.190). For LOF, paper Table 10 reports Accuracy = 0.949 "
        "and MAE = 0.06 (whereas 1 - Accuracy = 0.051)."
    )
    lines.append(
        "4. **Unexplained 'Standard Deviation of Accuracy' column**: Table 10 lists standard deviation values "
        "(XGBoost GA: 0.109, LOF: 0.103, CART: 0.035, XGBoost default: 0.107) without explaining whether "
        "these derive from cross-validation folds, repeated seeds, or bootstrapping."
    )
    lines.append("")

    # Prerequisite inputs
    lines.append("## 6. Prerequisite Result Files Consumed")
    lines.append("")
    for k, p in input_files.items():
        lines.append(f"- `{k}`: `{p.name}`")

    lines.append("")
    return "\n".join(lines)


def generate_benchmark(
    cfg: dict[str, Any] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate master benchmark outputs across all completed Phase 1 experiments.

    Args:
        cfg: Optional configuration dictionary.
        results_dir: Optional path to results directory.

    Returns:
        dict containing out_json, out_csv, out_md file paths, rows, and checks.

    Raises:
        FileNotFoundError: If any prerequisite result file is missing.
        ValueError: If the Phase 1.5 split report or its class counts are missing.
    """
    if cfg is None:
        cfg_path = Path("config/config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    if results_dir is None:
        results_dir = Path(cfg.get("paths", {}).get("results", "results/"))

    # 1. Load prerequisite results
    prereqs, input_paths = load_all_prerequisite_results(results_dir)

    # 2. Test-set diagnostics from the Phase 1.5 split report (no fallbacks)
    diagnostics = extract_split_diagnostics(prereqs)

    # 3. Extract metrics and run cross-model consistency checks
    model_metrics = extract_model_metrics(prereqs)
    consistency_checks = perform_cross_model_checks(
        model_metrics, expected_n_test=diagnostics["test_rows"]
    )

    # 4. Build master rows
    rows = build_benchmark_rows(cfg, prereqs)

    # 5. Prepare output paths
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_json = results_dir / f"phase1_8_benchmark_{timestamp}.json"
    out_csv = results_dir / f"phase1_8_benchmark_{timestamp}.csv"
    out_md = results_dir / f"phase1_8_benchmark_{timestamp}.md"

    # 6. Write JSON
    json_payload = {
        "timestamp": timestamp,
        "config": cfg,
        "input_files": {k: str(p) for k, p in input_paths.items()},
        "diagnostics": diagnostics,
        "consistency_checks": consistency_checks,
        "rows": rows,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    # 7. Write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # 8. Write Markdown
    md_content = format_markdown_table(
        rows, diagnostics, consistency_checks, input_paths
    )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)

    return {
        "out_json": out_json,
        "out_csv": out_csv,
        "out_md": out_md,
        "rows": rows,
        "diagnostics": diagnostics,
        "consistency_checks": consistency_checks,
        "input_files": input_paths,
    }


if __name__ == "__main__":
    cfg_path = Path("config/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    result = generate_benchmark(cfg)

    print("\n=== Phase 1.8 Master Benchmark Generation Completed ===")
    print(f"JSON: {result['out_json']}")
    print(f"CSV:  {result['out_csv']}")
    print(f"MD:   {result['out_md']}")

    print("\n--- Consistency Checks ---")
    for chk in result["consistency_checks"]:
        status = "PASSED" if chk["passed"] else "FAILED"
        print(f"  [{status}] {chk['name']}")

    print("\n--- Benchmark Table Summary ---")
    for r in result["rows"]:
        acc_pso = f"{r['pipeline_a_pso_accuracy']:.4f}" if r["pipeline_a_pso_accuracy"] is not None else "N/A"
        paper_acc = f"{r['paper_accuracy']:.3f}" if r["paper_accuracy"] is not None else "N/A"
        delta = f"{r['delta_accuracy']:+.4f}" if r["delta_accuracy"] is not None else "N/A"
        print(
            f"  {r['model']:16} ({r['stage']:12}): Paper={paper_acc} | "
            f"Pipeline A={acc_pso} (Δ {delta}) | "
            f"Pipeline B={r['pipeline_b']}"
        )
