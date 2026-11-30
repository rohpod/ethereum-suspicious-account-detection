"""Phase 2.3: accuracy variants on Pipeline B without the token columns.

Variants (``docs/PHASE2_3_PLAN.md``):
    V0  SMOTE in each training fold, default decision rule   (baseline)
    V1  class weights instead of SMOTE, default rule         (XGBoost, SVM)
    V2  V0 + threshold tuned on out-of-fold training scores
    V3  V1 + threshold tuned on out-of-fold training scores  (XGBoost, SVM)

Paper reference: El-Attar et al., Cryptography 2025, 9, 63. The paper balances
classes with SMOTE (Section 4.2.4) and uses each model's default decision rule;
V1-V3 depart from it on purpose and are reported as "optimised".

The test set is never used to choose anything: each model's variant is chosen
by inner-CV suspicious-class F1 on the training set, under a rule fixed in the
plan; test results are then reported for every variant, with bootstrap
intervals.

Usage:
    python -m src.accuracy
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_recall_curve

from src.data import normalise_column_name
from src.evaluate import compute_metrics, write_results
from src.ga import GAFitness, build_tuned_model, class_weight_ratio, run_ga
from src.models import fit_predict_scores
from src.pipeline_b import build_pipeline_b_data, get_pipeline_b_ga_cfg
from src.profiling import latest_result
from src.pso import hash_index

MODELS = ("xgboost", "svm", "isolation_forest")
WEIGHTABLE = ("xgboost", "svm")
VARIANT_ORDER = ("V0", "V1", "V2", "V3")
TIE_TOLERANCE = 0.002
N_BOOT = 2000
REPORT_KEYS = ("precision", "recall", "f1", "pr_auc", "roc_auc", "mcc", "tn", "fp", "fn", "tp")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold maximising suspicious-class F1 (predict 1 if score >= t).

    Uses the distinct score values as candidates; ties go to the highest
    threshold (fewest positives).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return float(np.max(s)) + 1.0
    precision, recall, thresholds = precision_recall_curve(y, s)
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())
    return float(thresholds[best[-1]])


def cross_threshold_f1(fold_scores: list[np.ndarray], fold_labels: list[np.ndarray]) -> float:
    """Honest CV estimate for a tuned threshold.

    For each fold, the threshold is chosen on the other folds' out-of-fold
    scores and applied to this fold; returns the mean fold F1. This keeps the
    estimate comparable with the untuned variants' mean fold F1.
    """
    f1s = []
    for k in range(len(fold_scores)):
        others_s = np.concatenate([s for j, s in enumerate(fold_scores) if j != k])
        others_y = np.concatenate([y for j, y in enumerate(fold_labels) if j != k])
        t = best_f1_threshold(others_y, others_s)
        pred = (fold_scores[k] >= t).astype(int)
        f1s.append(f1_score(fold_labels[k], pred, pos_label=1, zero_division=0.0))
    return float(np.mean(f1s))


def select_variant(cv_f1: dict[str, float], tol: float = TIE_TOLERANCE) -> str:
    """Pick the variant with the best inner-CV F1; within ``tol`` the simpler wins.

    Simplicity order: V0 < V1 < V2 < V3. Only CV scores are used.
    """
    best = max(cv_f1.values())
    for name in VARIANT_ORDER:
        if name in cv_f1 and cv_f1[name] >= best - tol:
            return name
    raise ValueError("No variants to select from.")


def bootstrap_f1(
    y_true: np.ndarray,
    pred: np.ndarray,
    pred_ref: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict[str, float]:
    """95% bootstrap interval of test F1 and, if given, of F1(pred) - F1(pred_ref)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    f1s, diffs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        f1s[b] = f1_score(y[idx], pred[idx], pos_label=1, zero_division=0.0)
        if pred_ref is not None:
            diffs[b] = f1s[b] - f1_score(y[idx], pred_ref[idx], pos_label=1, zero_division=0.0)
    out = {"f1_lo": float(np.percentile(f1s, 2.5)), "f1_hi": float(np.percentile(f1s, 97.5))}
    if pred_ref is not None:
        out["diff_lo"] = float(np.percentile(diffs, 2.5))
        out["diff_hi"] = float(np.percentile(diffs, 97.5))
    return out


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------


def oof_scores(
    model: str, params: dict[str, Any], X: pd.DataFrame, y: pd.Series, cfg_ga: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Out-of-fold scores on the training set, using GA's exact folds and imbalance handling."""
    fitness = GAFitness(model, X, y, cfg_ga["ga"]["search_spaces"][model], cfg_ga)
    scores, labels = [], []
    for (X_tr, y_tr, X_val, y_val), ratio in zip(fitness.folds, fitness.fold_weight_ratio):
        _, s = fit_predict_scores(model, build_tuned_model(model, params, cfg_ga, ratio), X_tr, y_tr, X_val)
        scores.append(s)
        labels.append(np.asarray(y_val, dtype=int))
    return scores, labels


def fit_final(
    model: str, params: dict[str, Any], data: dict[str, Any], cfg_ga: dict[str, Any], weighted: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on the whole training set and return (default predictions, scores) on test.

    SMOTE variants fit on the SMOTE-resampled training set (as Pipeline B's
    evaluation does); weighted variants fit on the natural training set.
    """
    if weighted:
        ratio = class_weight_ratio(data["y_train_natural"])
        m = build_tuned_model(model, params, cfg_ga, ratio)
        return fit_predict_scores(model, m, data["X_train_natural"], data["y_train_natural"], data["X_test"])
    m = build_tuned_model(model, params, cfg_ga, None)
    return fit_predict_scores(model, m, data["X_train"], data["y_train"], data["X_test"])


def report_metrics(y_test: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    m = compute_metrics(y_true=y_test, y_pred=pred, scores=scores)
    return {k: m.get(k) for k in REPORT_KEYS}


def run_model(
    model: str, data: dict[str, Any], cfg: dict[str, Any], pipeline: str
) -> dict[str, Any]:
    """GA (V0, and V1 if weightable), threshold tuning (V2, V3), test scoring."""
    X, y = data["X_train_natural"], data["y_train_natural"]
    y_test = np.asarray(data["y_test"], dtype=int)
    idx_hash = hash_index(X.index)
    variants: dict[str, dict[str, Any]] = {}

    imbalances = [("V0", "smote", pipeline)]
    if model in WEIGHTABLE:
        imbalances.append(("V1", "class_weight", f"{pipeline}_cw"))

    for name, imbalance, ns in imbalances:
        cfg_ga = get_pipeline_b_ga_cfg(cfg)
        if imbalance != "smote":
            cfg_ga["ga"]["imbalance"] = imbalance
        t0 = time.perf_counter()
        ga = run_ga(model, X, y, cfg_ga, pipeline=ns, train_index_hash=idx_hash)
        ga_seconds = time.perf_counter() - t0
        weighted = imbalance == "class_weight"
        pred, scores = fit_final(model, ga["best_params"], data, cfg_ga, weighted)
        variants[name] = {
            "imbalance": imbalance, "threshold": "default", "best_params": ga["best_params"],
            "cv_f1": ga["best_fitness"], "ga_seconds": ga_seconds, "ga_cached": ga.get("cached", False),
            "ga_evaluations": ga["evaluations"], "test": report_metrics(y_test, pred, scores), "_pred": pred,
        }

        # Threshold-tuned twin (V2 from V0, V3 from V1)
        tuned = "V2" if name == "V0" else "V3"
        f_scores, f_labels = oof_scores(model, ga["best_params"], X, y, cfg_ga)
        thr = best_f1_threshold(np.concatenate(f_labels), np.concatenate(f_scores))
        pred_t = (scores >= thr).astype(int)
        variants[tuned] = {
            "imbalance": imbalance, "threshold": thr, "best_params": ga["best_params"],
            "cv_f1": cross_threshold_f1(f_scores, f_labels),
            "test": report_metrics(y_test, pred_t, scores), "_pred": pred_t,
        }

    cv = {k: v["cv_f1"] for k, v in variants.items()}
    chosen = select_variant(cv)
    ref = variants["V0"]["_pred"]
    for name, v in variants.items():
        v["bootstrap"] = bootstrap_f1(y_test, v.pop("_pred"), None if name == "V0" else ref)
    return {"variants": dict(sorted(variants.items())), "selected": chosen}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def format_markdown(payload: dict[str, Any]) -> str:
    """Render the accuracy results as Markdown."""
    lines = [
        "# Accuracy variants on Pipeline B (Phase 2.3)", "",
        (f"Generated {payload['timestamp_utc']} (UTC). Headline feature set: Pipeline B **without** the "
         f"token columns ({payload['n_features']} PSO features). Test set: {payload['test_counts']}. "
         "The variant marked **chosen** has the best inner-CV F1 on the training set (ties within "
         f"{TIE_TOLERANCE} go to the simpler variant); test results never influence the choice."), "",
        ("V0 = SMOTE, default rule (baseline); V1 = class weights; V2 = V0 + tuned threshold; "
         "V3 = V1 + tuned threshold. Intervals: 95% bootstrap over test accounts (2,000 resamples)."), "",
    ]
    for model, r in payload["models"].items():
        lines += [f"## {model}", "",
                  ("| Variant | Inner-CV F1 | Test F1 [95% CI] | ΔF1 vs V0 [95% CI] | Precision | Recall "
                   "| PR-AUC | MCC | False alarms | Missed |"),
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, v in r["variants"].items():
            t, b = v["test"], v["bootstrap"]
            diff = "-" if name == "V0" else (
                f"{t['f1'] - r['variants']['V0']['test']['f1']:+.4f} [{b['diff_lo']:+.4f}, {b['diff_hi']:+.4f}]")
            mark = " **chosen**" if name == r["selected"] else ""
            lines.append(
                f"| {name}{mark} | {v['cv_f1']:.4f} | {t['f1']:.4f} [{b['f1_lo']:.4f}, {b['f1_hi']:.4f}] | "
                f"{diff} | {t['precision']:.4f} | {t['recall']:.4f} | {t['pr_auc']:.4f} | {t['mcc']:.4f} | "
                f"{t['fp']} | {t['fn']} |")
        lines.append("")
    wt = payload.get("with_token_v0", {})
    if wt:
        lines += ["## Caveat: with the token column (previous headline, V0 only)", "",
                  "| Model | Test F1 | PR-AUC | False alarms | Missed |", "|---|---:|---:|---:|---:|"]
        for m, t in wt.items():
            lines.append(f"| {m} | {t['f1']:.4f} | {t['pr_auc']:.4f} | {t['fp']} | {t['fn']} |")
    chk = payload["checks"]
    lines += ["", "## Checks", "",
              f"- V0 code path reproduces the committed with-token B GA test metrics: **{chk['reproduces_with_token_v0']}**"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def reproduce_with_token_v0(cfg: dict[str, Any]) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Run V0 on the with-token B data (GA cache hit) and compare with committed results."""
    data = build_pipeline_b_data(cfg)
    cfg_ga = get_pipeline_b_ga_cfg(cfg)
    ok, table = True, {}
    for model in MODELS:
        ref = latest_result(cfg.get("paths", {}).get("results", "results/"), f"phase2_0c_ga_b_{model}")
        ga = run_ga(model, data["X_train_natural"], data["y_train_natural"], cfg_ga,
                    pipeline="pipeline_b", train_index_hash=hash_index(data["X_train_natural"].index))
        pred, scores = fit_final(model, ga["best_params"], data, cfg_ga, weighted=False)
        t = report_metrics(np.asarray(data["y_test"], dtype=int), pred, scores)
        table[model] = t
        if ref is None or any(
            not np.isclose(t[k], ref["test_metrics"][k], rtol=0, atol=1e-12) for k in ("f1", "pr_auc", "mcc")
        ):
            ok = False
    return ok, table


def run_accuracy(cfg: dict[str, Any], models: tuple[str, ...] = MODELS) -> dict[str, Any]:
    """Run Phase 2.3 and write ``results/phase2_3_accuracy_<ts>.{json,md}``."""
    t_start = time.perf_counter()
    print("[1/2] Checking the V0 code path against the committed with-token B results ...", flush=True)
    ok, with_token = reproduce_with_token_v0(cfg)
    print(f"    reproduces committed results: {ok}", flush=True)

    token_cols = [normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])]
    data = build_pipeline_b_data(cfg, exclude_columns=token_cols, pso_pipeline="pipeline_b_no_token")
    results: dict[str, Any] = {}
    for model in models:
        print(f"[2/2] {model}: variants on Pipeline B without token columns ...", flush=True)
        results[model] = run_model(model, data, cfg, pipeline="pipeline_b_no_token")
        sel = results[model]["selected"]
        t = results[model]["variants"][sel]["test"]
        print(f"    chosen {sel}: test F1 {t['f1']:.4f} (V0 {results[model]['variants']['V0']['test']['f1']:.4f})",
              flush=True)

    y_test = np.asarray(data["y_test"], dtype=int)
    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "feature_set": "pipeline_b_no_token",
        "n_features": data["X_train"].shape[1],
        "feature_names": list(data["X_train"].columns),
        "test_counts": {"benign": int((y_test == 0).sum()), "suspicious": int((y_test == 1).sum())},
        "selection_rule": f"max inner-CV F1; ties within {TIE_TOLERANCE} to the simpler of V0<V1<V2<V3",
        "models": results,
        "with_token_v0": with_token,
        "checks": {"reproduces_with_token_v0": ok},
        "wall_seconds": time.perf_counter() - t_start,
    }
    out = write_results("phase2_3", "accuracy", payload, cfg, {"total": payload["wall_seconds"]})
    out.with_suffix(".md").write_text(format_markdown(payload), encoding="utf-8")
    print(f"Results written to: {out} and {out.with_suffix('.md')}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.3 accuracy variants on Pipeline B (no token columns).")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    payload = run_accuracy(cfg, tuple(args.models))
    print()
    print(format_markdown(payload))


if __name__ == "__main__":
    main()
