"""Diagnostic analysis module for Ethereum suspicious account detection.

Reference:
- PLAN.md Phase 2.0 (Task 2.0c Part 1: Duplicate Diagnostics)
- docs/ASSUMPTIONS.md (Duplicate feature vectors and addresses retention policy)

Provides:
- Exact duplicate feature detection overall and per class on the cleaned, unscaled 47-feature matrix.
- Contradictory group detection (identical feature vectors with conflicting labels).
- Train/test leakage overlap detection (test rows whose exact feature vector appears in train split).
- XGBoost evaluation comparing full natural test set vs. strictly unseen test rows.
- Token-proxy diagnostic: how much the ERC20 most-sent-token column, which nearly
  reveals the label, contributes to Pipeline A and Pipeline B results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data import (
    TokenFrequencyEncoder,
    load_raw,
    normalise_column_name,
    split_columns,
)
from src.evaluate import (
    compute_metrics,
    majority_baseline,
    write_results,
)
from src.models import (
    build_isolation_forest,
    build_svm,
    build_xgboost,
    fit_predict_scores,
)
from src.pipeline_a import build_pipeline_a_data, prepare_scaled_matrix
from src.pipeline_b import (
    build_pipeline_b_data,
    evaluate_rung_models,
    get_pipeline_b_cfg,
)
from src.preprocess import clean_missing, split_stratified
from src.pso import run_pso

TOKEN_CATEGORIES = ("blank", "0", "missing", "other")
SUMMARY_METRIC_KEYS = ("accuracy", "f1", "roc_auc", "pr_auc", "mcc")


def compute_duplicate_diagnostics(
    X_all: pd.DataFrame,
    y_all: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute detailed duplicate, contradiction, and train/test leakage statistics.

    Args:
        X_all: Full cleaned and encoded feature matrix (unscaled).
        y_all: Full target labels Series.
        X_train: Training feature matrix (unscaled).
        y_train: Training target labels Series.
        X_test: Testing feature matrix (unscaled).
        y_test: Testing target labels Series.

    Returns:
        Dictionary containing:
        - duplicate_rows: Counts of duplicate rows (keep='first' and keep=False) overall and per class.
        - contradictory_groups: Count of identical-feature clusters with conflicting labels.
        - train_test_overlap: Counts of test rows appearing in train, and unseen test rows.
        - unseen_mask: Boolean array marking unseen test rows.
    """
    # (a) Exact duplicate feature rows overall and per class
    # keep='first' counts redundant rows beyond the first instance
    dup_redundant_mask = X_all.duplicated(keep="first")
    # keep=False marks all rows that belong to any duplicate group
    dup_cluster_mask = X_all.duplicated(keep=False)

    total_rows = len(X_all)
    dup_redundant_count = int(dup_redundant_mask.sum())
    dup_cluster_count = int(dup_cluster_mask.sum())

    dup_redundant_by_class = {
        int(k): int(v) for k, v in y_all[dup_redundant_mask].value_counts().items()
    }
    dup_redundant_by_class.setdefault(0, 0)
    dup_redundant_by_class.setdefault(1, 0)

    dup_cluster_by_class = {
        int(k): int(v) for k, v in y_all[dup_cluster_mask].value_counts().items()
    }
    dup_cluster_by_class.setdefault(0, 0)
    dup_cluster_by_class.setdefault(1, 0)

    # (b) Contradictory groups (identical feature vectors, different labels)
    # Convert features to tuple representation for exact hash grouping
    feature_tuples_all = [tuple(row) for row in X_all.values]
    grouped_labels: dict[tuple[Any, ...], list[int]] = {}
    for feat_tup, label in zip(feature_tuples_all, y_all):
        grouped_labels.setdefault(feat_tup, []).append(int(label))

    contradictory_groups_count = 0
    contradictory_rows_count = 0
    contradictory_samples: list[dict[str, Any]] = []

    for feat_tup, labels in grouped_labels.items():
        if len(set(labels)) > 1:
            contradictory_groups_count += 1
            contradictory_rows_count += len(labels)
            if len(contradictory_samples) < 5:
                contradictory_samples.append({
                    "cluster_size": len(labels),
                    "label_counts": {
                        0: labels.count(0),
                        1: labels.count(1),
                    },
                })

    # (c) Test rows appearing in train vs. unseen test rows
    train_feature_set = {tuple(row) for row in X_train.values}
    test_in_train = [tuple(row) in train_feature_set for row in X_test.values]
    test_in_train_arr = np.array(test_in_train, dtype=bool)
    unseen_test_arr = ~test_in_train_arr

    overlap_count = int(test_in_train_arr.sum())
    overlap_by_class = {
        int(k): int(v) for k, v in y_test[test_in_train_arr].value_counts().items()
    }
    overlap_by_class.setdefault(0, 0)
    overlap_by_class.setdefault(1, 0)

    unseen_count = int(unseen_test_arr.sum())
    unseen_by_class = {
        int(k): int(v) for k, v in y_test[unseen_test_arr].value_counts().items()
    }
    unseen_by_class.setdefault(0, 0)
    unseen_by_class.setdefault(1, 0)

    return {
        "duplicate_rows": {
            "total_rows": total_rows,
            "redundant_rows_count": dup_redundant_count,
            "redundant_ratio": float(dup_redundant_count / total_rows) if total_rows > 0 else 0.0,
            "redundant_by_class": dup_redundant_by_class,
            "cluster_rows_count": dup_cluster_count,
            "cluster_ratio": float(dup_cluster_count / total_rows) if total_rows > 0 else 0.0,
            "cluster_by_class": dup_cluster_by_class,
        },
        "contradictory_groups": {
            "groups_count": contradictory_groups_count,
            "rows_count": contradictory_rows_count,
            "samples": contradictory_samples,
        },
        "train_test_overlap": {
            "test_total": len(X_test),
            "test_rows_in_train_count": overlap_count,
            "test_rows_in_train_ratio": float(overlap_count / len(X_test)) if len(X_test) > 0 else 0.0,
            "test_rows_in_train_by_class": overlap_by_class,
            "unseen_test_count": unseen_count,
            "unseen_test_ratio": float(unseen_count / len(X_test)) if len(X_test) > 0 else 0.0,
            "unseen_test_by_class": unseen_by_class,
        },
        "unseen_mask": unseen_test_arr,
    }


def run_duplicate_diagnostic(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute complete duplicate diagnostic and XGBoost evaluation.

    Args:
        cfg: Base configuration dictionary.

    Returns:
        dict containing out_file path, diagnostic reports, and performance metrics.
    """
    t_start = time.time()
    cfg_b = get_pipeline_b_cfg(cfg)

    # 1. Load raw data and clean numeric NaNs
    df, _ = load_raw(cfg_b)
    X_raw, y_raw, meta_raw = split_columns(df, cfg_b)
    X_clean, y_clean, meta_clean, clean_report = clean_missing(
        X_raw, y_raw, meta_raw, cfg_b
    )

    # 2. Split first using rung B semantics
    X_train_raw, X_test_raw, y_train_nat, y_test_nat = split_stratified(
        X_clean, y_clean, cfg_b
    )

    # 3. Fit TokenFrequencyEncoder on train only, transform both
    cat_cols = cfg_b.get("data", {}).get("categorical_columns", [])
    encoder = TokenFrequencyEncoder(columns=cat_cols)
    X_train_enc = encoder.fit_transform(X_train_raw)
    X_test_enc = encoder.transform(X_test_raw)

    # Combine back to form the full cleaned, unscaled 47-feature matrix
    X_all_enc = pd.concat([X_train_enc, X_test_enc]).loc[X_clean.index]
    y_all = y_clean.copy()

    # 4. Compute duplicate and contradiction diagnostics on the 47-feature matrix
    t_diag_start = time.time()
    diag_res = compute_duplicate_diagnostics(
        X_all_enc, y_all, X_train_enc, y_train_nat, X_test_enc, y_test_nat
    )
    t_diag = time.time() - t_diag_start
    unseen_mask = diag_res["unseen_mask"]

    # 5. Build rung B dataset (scaled, PSO features selected, SMOTE'd train)
    t_prep_start = time.time()
    b_data = build_pipeline_b_data(cfg, force_pso=False)
    t_prep = time.time() - t_prep_start

    X_train_res = b_data["X_train"]
    y_train_res = b_data["y_train"]
    X_test_b = b_data["X_test"]
    y_test_b = b_data["y_test"]

    # 6. Fit default XGBoost on rung B's SMOTE'd train
    t_fit_start = time.time()
    xgb_model = build_xgboost(cfg=cfg_b)
    y_pred, scores = fit_predict_scores(
        "xgboost", xgb_model, X_train_res, y_train_res, X_test_b
    )
    t_fit = time.time() - t_fit_start

    # (i) Full natural test set metrics (assert matches 2.0b within 1e-9)
    full_metrics = compute_metrics(y_true=y_test_b, y_pred=y_pred, scores=scores)
    full_maj_baseline = majority_baseline(y_test_b)

    # Load 2.0b results to verify reproduction
    results_dir = Path(cfg.get("paths", {}).get("results", "results/"))
    matches_20b = sorted(results_dir.glob("phase2_0b_pipeline_b_ladder_*.json"))
    if matches_20b:
        with open(matches_20b[-1], "r", encoding="utf-8") as f:
            res_20b = json.load(f)
        xgb_20b = res_20b.get("rungs", {}).get("b", {}).get("models", {}).get("xgboost", {}).get("metrics", {})
        if xgb_20b:
            for metric_k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc"]:
                diff = abs(full_metrics[metric_k] - xgb_20b[metric_k])
                assert diff < 1e-9, (
                    f"Reproduction mismatch for {metric_k}: {full_metrics[metric_k]} != {xgb_20b[metric_k]} (diff={diff})"
                )

    # (ii) Unseen test rows metrics and majority baseline
    y_test_unseen = y_test_b[unseen_mask]
    y_pred_unseen = y_pred[unseen_mask]
    scores_unseen = scores[unseen_mask]

    unseen_metrics = compute_metrics(
        y_true=y_test_unseen, y_pred=y_pred_unseen, scores=scores_unseen
    )
    unseen_maj_baseline = majority_baseline(y_test_unseen)

    total_time = time.time() - t_start
    timings = {
        "diagnostics_analysis": t_diag,
        "data_prep": t_prep,
        "xgboost_fit_predict": t_fit,
        "total": total_time,
    }

    payload = {
        "diagnostic_summary": {
            "duplicate_rows": diag_res["duplicate_rows"],
            "contradictory_groups": diag_res["contradictory_groups"],
            "train_test_overlap": diag_res["train_test_overlap"],
        },
        "full_test_evaluation": {
            "test_rows": len(y_test_b),
            "class_counts": {int(k): int(v) for k, v in y_test_b.value_counts().items()},
            "majority_baseline": full_maj_baseline,
            "metrics": full_metrics,
        },
        "unseen_test_evaluation": {
            "test_rows": int(unseen_mask.sum()),
            "class_counts": {int(k): int(v) for k, v in y_test_unseen.value_counts().items()},
            "majority_baseline": unseen_maj_baseline,
            "metrics": unseen_metrics,
        },
        "deltas_full_vs_unseen": {
            k: float(unseen_metrics[k] - full_metrics[k])
            for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc"]
        },
    }

    out_file = write_results(
        phase="phase2_0c",
        name="duplicates",
        payload=payload,
        cfg=cfg,
        timings=timings,
    )

    return {
        "out_file": out_file,
        "payload": payload,
        "timings": timings,
    }


def token_category(values: pd.Series) -> pd.Series:
    """Classify raw token-column values into blank, "0", missing or other.

    Works on the RAW (pre-encoding) column. "blank" is a present value that is
    empty or whitespace-only; "missing" is NaN/None (an empty CSV cell or a
    token literally named ``None`` parsed as NaN); "0" is the string zero.

    Args:
        values: Raw token-type column.

    Returns:
        Series of category labels from ``TOKEN_CATEGORIES``.
    """

    def _category(val: Any) -> str:
        if pd.isna(val):
            return "missing"
        text = str(val).strip()
        if text == "":
            return "blank"
        if text == "0":
            return "0"
        return "other"

    return values.map(_category)


def token_proxy_rule_predictions(values: pd.Series) -> np.ndarray:
    """Predict "suspicious" iff the raw most-sent-token value is blank/whitespace.

    Args:
        values: Raw token-type column.

    Returns:
        Integer array (1 = suspicious, 0 = benign).
    """
    return (token_category(values) == "blank").to_numpy(dtype=int)


def evaluate_token_proxy_rule(values: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Evaluate the single-column token rule and cross-tabulate category vs class.

    Args:
        values: Raw token-type column.
        y: Binary labels aligned with ``values`` (0 = benign, 1 = suspicious).

    Returns:
        dict with ``n``, ``metrics`` (via ``compute_metrics``), the always-benign
        ``majority_baseline`` and a ``crosstab`` mapping category to class counts.
    """
    y_arr = np.asarray(y, dtype=int)
    y_pred = token_proxy_rule_predictions(values)
    metrics = compute_metrics(y_true=y_arr, y_pred=y_pred, scores=y_pred.astype(float))
    cats = token_category(values).to_numpy()
    crosstab = {
        cat: {
            "0": int(((cats == cat) & (y_arr == 0)).sum()),
            "1": int(((cats == cat) & (y_arr == 1)).sum()),
        }
        for cat in TOKEN_CATEGORIES
    }
    return {
        "n": len(y_arr),
        "metrics": metrics,
        "majority_baseline": majority_baseline(y_arr),
        "crosstab": crosstab,
    }


def evaluate_default_models_a(
    data: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit default XGBoost, SVM and Isolation Forest on Pipeline A data.

    Mirrors the model set and construction used by ``run_pipeline_a_defaults``.

    Args:
        data: Dict from ``build_pipeline_a_data``.
        cfg: Configuration dictionary.

    Returns:
        dict with ``features``, ``n_features``, ``majority_baseline`` and
        ``models`` (name -> {"metrics": ...}).
    """
    models = [
        ("xgboost", build_xgboost(cfg=cfg)),
        ("svm", build_svm(cfg=cfg)),
        ("isolation_forest", build_isolation_forest(cfg=cfg)),
    ]
    out: dict[str, Any] = {}
    for name, model in models:
        y_pred, scores = fit_predict_scores(
            name, model, data["X_train"], data["y_train"], data["X_test"]
        )
        out[name] = {
            "metrics": compute_metrics(
                y_true=data["y_test"], y_pred=y_pred, scores=scores
            )
        }
    return {
        "features": list(data["feature_names"]),
        "n_features": len(data["feature_names"]),
        "majority_baseline": majority_baseline(data["y_test"]),
        "models": out,
    }


def format_token_proxy_summary(payload: dict[str, Any]) -> str:
    """Render the token-proxy results as a fixed-width summary table.

    Rows are variants (single-column rule and default models per pipeline
    variant); columns are accuracy, F1 (suspicious), ROC-AUC, PR-AUC and MCC.

    Args:
        payload: Payload produced by ``run_token_proxy_diagnostic``.

    Returns:
        Multi-line string.
    """

    def _fmt(val: Any) -> str:
        return f"{val:.4f}" if isinstance(val, (int, float)) else "N/A"

    header = f"{'Variant':<58} | " + " | ".join(
        f"{k:<8}" for k in ("accuracy", "f1", "roc_auc", "pr_auc", "mcc")
    )
    lines = [header, "-" * len(header)]

    def _add(label: str, metrics: dict[str, Any]) -> None:
        cells = " | ".join(f"{_fmt(metrics.get(k)):<8}" for k in SUMMARY_METRIC_KEYS)
        lines.append(f"{label:<58} | {cells}")

    for key, rule in payload["single_column_rule"].items():
        _add(f"rule(blank->suspicious) [{key}]", rule["metrics"])
    for pipeline in ("pipeline_a", "pipeline_b"):
        for variant, vres in payload[pipeline].items():
            for model, mres in vres["models"].items():
                _add(f"{pipeline[-1].upper()} / {variant} / {model}", mres["metrics"])
    return "\n".join(lines)


def run_token_proxy_diagnostic(cfg: dict[str, Any]) -> dict[str, Any]:
    """Measure how much the ERC20 most-sent-token column drives the results.

    Paper reference: Table A2 lists both token columns (most sent and most
    received ERC20 token type) as features, whereas Table 2 (the 14 PSO-selected
    features) selects neither. Our PSO selected the most-sent column in both
    Pipeline A and Pipeline B, and that column nearly reveals the label: a blank
    or whitespace-only raw value is always suspicious, while "0" or a missing
    value is always benign. The pipelines keep the column; this diagnostic only
    quantifies its impact.

    Steps:
    (a) Single-column rule (blank -> suspicious, else benign) on the RAW column:
        Pipeline A cleaned data (all rows after ``clean_missing``) and Pipeline B's
        natural stratified test split, plus the category-vs-class cross-tab.
    (b) Pipeline A default XGBoost, SVM and Isolation Forest on (i) the cached PSO
        features, (ii) those minus the proxy column, (iii) a fresh PSO run
        (cache ``pso_pipeline_a_no_token.json``) with both token columns removed
        from the candidate pool, run on the same cleaned, encoded, scaled data.
    (c) Pipeline B default XGBoost, SVM, IF, CART and LOF on (i) current B,
        (ii) B with the proxy dropped from the selected list, (iii) B with both
        token columns excluded before PSO (cache ``pso_pipeline_b_no_token.json``).

    The proxy column name comes from ``diagnostics.token_proxy_column`` and the
    token columns from ``data.categorical_columns`` (both normalised).

    Args:
        cfg: Base configuration dictionary.

    Returns:
        dict with ``out_file``, ``payload`` and ``timings``.
    """
    t_start = time.time()
    timings: dict[str, float] = {}

    proxy_col = normalise_column_name(
        cfg["diagnostics"]["token_proxy_column"]
    )
    token_cols = [
        normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])
    ]
    cfg_b = get_pipeline_b_cfg(cfg)

    # (a) Single-column rule on raw values
    t0 = time.time()
    df, _ = load_raw(cfg)
    X_raw, y_raw, meta_raw = split_columns(df, cfg)
    X_clean, y_clean, _meta, _rep = clean_missing(X_raw, y_raw, meta_raw, cfg)
    _, X_test_raw_b, _, y_test_b = split_stratified(X_clean, y_clean, cfg_b)
    rule = {
        "pipeline_a_cleaned": evaluate_token_proxy_rule(X_clean[proxy_col], y_clean),
        "pipeline_b_test": evaluate_token_proxy_rule(X_test_raw_b[proxy_col], y_test_b),
    }
    timings["single_column_rule"] = time.time() - t0

    # (b) Pipeline A variants
    pipeline_a: dict[str, Any] = {}
    t0 = time.time()
    data_cur = build_pipeline_a_data(cfg, feature_set="pso")
    pipeline_a["current_pso"] = evaluate_default_models_a(data_cur, cfg)
    cur_features = list(data_cur["feature_names"])
    timings["a_current_pso"] = time.time() - t0

    t0 = time.time()
    minus_features = [f for f in cur_features if f != proxy_col]
    data_minus = build_pipeline_a_data(cfg, features=minus_features)
    pipeline_a["pso_minus_proxy"] = evaluate_default_models_a(data_minus, cfg)
    pipeline_a["pso_minus_proxy"]["proxy_was_selected"] = proxy_col in cur_features
    timings["a_pso_minus_proxy"] = time.time() - t0

    t0 = time.time()
    X_scaled, y_scaled, _ = prepare_scaled_matrix(cfg)
    pso_a = run_pso(
        X_scaled.drop(columns=token_cols), y_scaled, cfg, pipeline="pipeline_a_no_token"
    )
    data_rerun = build_pipeline_a_data(cfg, features=pso_a["selected_features"])
    pipeline_a["pso_rerun_no_token"] = evaluate_default_models_a(data_rerun, cfg)
    pipeline_a["pso_rerun_no_token"]["pso"] = {
        "n_selected": pso_a["n_selected"],
        "best_rmse": pso_a["best_rmse"],
        "selected_features": pso_a["selected_features"],
    }
    timings["a_pso_rerun_no_token"] = time.time() - t0

    # (c) Pipeline B variants
    pipeline_b: dict[str, Any] = {}
    b_variants = [
        ("current_b", {}),
        ("b_minus_proxy", {"drop_selected": [proxy_col]}),
        (
            "b_rerun_no_token",
            {"exclude_columns": token_cols, "pso_pipeline": "pipeline_b_no_token"},
        ),
    ]
    for name, kwargs in b_variants:
        t0 = time.time()
        b_data = build_pipeline_b_data(cfg, **kwargs)
        rung, _timings = evaluate_rung_models(b_data, b_data["cfg_b"], f"token_proxy_{name}")
        entry = {
            "features": list(b_data["feature_names"]),
            "n_features": len(b_data["feature_names"]),
            "majority_baseline": rung["majority_baseline"],
            "split_report": rung["split_report"],
            "models": rung["models"],
            "consistency_checks": rung["consistency_checks"],
            "pso": b_data["pso_result"],
        }
        if name == "b_minus_proxy":
            entry["dropped_selected"] = b_data["dropped_selected"]
        if name == "b_rerun_no_token":
            entry["excluded_columns"] = b_data["excluded_columns"]
        pipeline_b[name] = entry
        timings[f"b_{name}"] = time.time() - t0

    timings["total"] = time.time() - t_start
    payload = {
        "token_proxy_column": proxy_col,
        "token_columns": token_cols,
        "single_column_rule": rule,
        "pipeline_a": pipeline_a,
        "pipeline_b": pipeline_b,
    }
    out_file = write_results(
        phase="phase1_9",
        name="token_proxy",
        payload=payload,
        cfg=cfg,
        timings=timings,
    )
    return {"out_file": out_file, "payload": payload, "timings": timings}


def print_diagnostic_summary(payload: dict[str, Any]) -> None:
    """Print readable console summary of duplicate diagnostics."""
    diag = payload["diagnostic_summary"]
    dups = diag["duplicate_rows"]
    contra = diag["contradictory_groups"]
    overlap = diag["train_test_overlap"]
    full_eval = payload["full_test_evaluation"]
    unseen_eval = payload["unseen_test_evaluation"]

    print("\n==========================================================================================")
    print("  DUPLICATE & TRAIN/TEST LEAKAGE DIAGNOSTIC SUMMARY")
    print("==========================================================================================")
    print(f"(a) Exact Duplicate Feature Rows (Cleaned 47-Feature Matrix, N={dups['total_rows']}):")
    print(
        f"    - Redundant rows (keep='first'): {dups['redundant_rows_count']} "
        f"({dups['redundant_ratio']*100:.2f}% of dataset)"
    )
    print(f"      By class: Benign (0) = {dups['redundant_by_class'][0]}, Suspicious (1) = {dups['redundant_by_class'][1]}")
    print(
        f"    - Cluster rows (keep=False):   {dups['cluster_rows_count']} "
        f"({dups['cluster_ratio']*100:.2f}% of dataset)"
    )
    print(f"      By class: Benign (0) = {dups['cluster_by_class'][0]}, Suspicious (1) = {dups['cluster_by_class'][1]}")

    print(f"\n(b) Contradictory Groups (Identical features, Different labels):")
    print(f"    - Contradictory groups found: {contra['groups_count']}")
    print(f"    - Total rows involved:        {contra['rows_count']}")

    print(f"\n(c) Train/Test Feature Overlap (Stratified Split, Test N={overlap['test_total']}):")
    print(
        f"    - Test rows appearing in train: {overlap['test_rows_in_train_count']} "
        f"({overlap['test_rows_in_train_ratio']*100:.2f}% of test set)"
    )
    print(f"      By class: Benign (0) = {overlap['test_rows_in_train_by_class'][0]}, Suspicious (1) = {overlap['test_rows_in_train_by_class'][1]}")
    print(
        f"    - Unseen test rows:             {overlap['unseen_test_count']} "
        f"({overlap['unseen_test_ratio']*100:.2f}% of test set)"
    )
    print(f"      By class: Benign (0) = {overlap['unseen_test_by_class'][0]}, Suspicious (1) = {overlap['unseen_test_by_class'][1]}")

    print("\n==========================================================================================")
    print("  XGBOOST TEST PERFORMANCE: FULL TEST SET vs. UNSEEN TEST ROWS")
    print("==========================================================================================")
    header = (
        f"{'Evaluation Subset':<22} | {'N_test':<6} | {'Majority':<8} | {'Accuracy':<8} | "
        f"{'Precision':<9} | {'Recall(Susp)':<12} | {'F1':<8} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'MCC':<8}"
    )
    print(header)
    print("-" * len(header))

    fm = full_eval["metrics"]
    fmaj = full_eval["majority_baseline"]
    print(
        f"{'Full Natural Test':<22} | {full_eval['test_rows']:<6} | {fmaj['accuracy']:<8.4f} | "
        f"{fm['accuracy']:<8.4f} | {fm['precision']:<9.4f} | {fm['recall']:<12.4f} | "
        f"{fm['f1']:<8.4f} | {fm['roc_auc']:<8.4f} | {fm['pr_auc']:<8.4f} | {fm['mcc']:<8.4f}"
    )

    um = unseen_eval["metrics"]
    umaj = unseen_eval["majority_baseline"]
    print(
        f"{'Unseen Test Rows Only':<22} | {unseen_eval['test_rows']:<6} | {umaj['accuracy']:<8.4f} | "
        f"{um['accuracy']:<8.4f} | {um['precision']:<9.4f} | {um['recall']:<12.4f} | "
        f"{um['f1']:<8.4f} | {um['roc_auc']:<8.4f} | {um['pr_auc']:<8.4f} | {um['mcc']:<8.4f}"
    )

    deltas = payload["deltas_full_vs_unseen"]
    print(f"\nDelta (Unseen - Full):")
    print(
        f"  Acc: {deltas['accuracy']:+.4f} | Prec: {deltas['precision']:+.4f} | "
        f"Rec: {deltas['recall']:+.4f} | F1: {deltas['f1']:+.4f} | "
        f"ROC-AUC: {deltas['roc_auc']:+.4f} | PR-AUC: {deltas['pr_auc']:+.4f} | MCC: {deltas['mcc']:+.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnostics for Ethereum account detection.")
    parser.add_argument(
        "--duplicates",
        action="store_true",
        help="Run duplicate, contradiction, and train/test leakage diagnostic.",
    )
    parser.add_argument(
        "--token-proxy",
        action="store_true",
        help="Measure the impact of the ERC20 most-sent-token label-proxy column.",
    )
    args = parser.parse_args()

    if not args.duplicates and not args.token_proxy:
        parser.print_help()
        exit(0)

    cfg_path = Path("config/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.duplicates:
        res = run_duplicate_diagnostic(cfg)
        print_diagnostic_summary(res["payload"])
        print(f"\nDiagnostic results written to: {res['out_file']}")

    if args.token_proxy:
        tp = run_token_proxy_diagnostic(cfg)
        print("\n=== Token-proxy diagnostic ===")
        print(format_token_proxy_summary(tp["payload"]))
        print(f"\nDiagnostic results written to: {tp['out_file']}")
