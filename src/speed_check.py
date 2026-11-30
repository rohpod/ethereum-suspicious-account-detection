"""Phase 2.2: check that the faster GA reproduces the 2026-11-30 results.

Reruns GA at the paper's full budget (population 50, 20 generations,
stratified 5-fold; Sections 4.3 and 5) with the Phase 2.2 speed settings from
``config/config.yaml`` (parallel workers, duplicate reuse, SMOTE once per
fold), and compares every result with the latest committed full run:

- Pipeline B: ``results/phase2_0c_ga_b_<model>_*.json``
- Pipeline A (PSO features): ``results/phase1_6_ga_<model>_pso_*.json``

Compared: best hyperparameters, best CV fitness, evaluation count, test
confusion matrix and test metrics. Also reports wall time before and after.

GA runs with per-evaluation timing, which bypasses the GA cache, so no cache
file is read or written. Plan: ``docs/PHASE2_2_PLAN.md``.

Usage:
    python -m src.speed_check                       # B and A, all three models
    python -m src.speed_check --pipelines b --models svm
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import yaml

from src.evaluate import write_results
from src.ga import evaluate_ga_on_test, resolve_n_workers, run_ga
from src.pipeline_a import build_pipeline_a_data
from src.pipeline_b import (
    build_pipeline_b_data,
    evaluate_ga_ladder,
    get_pipeline_b_ga_cfg,
)
from src.profiling import latest_result, summarise_eval_timings
from src.pso import hash_index

MODELS = ("xgboost", "isolation_forest", "svm")
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
    return a == b


def compare_runs(new: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """Field-by-field comparison of a new GA run with its reference run.

    Args:
        new: dict with best_params, best_fitness, evaluations, test_metrics.
        ref: same keys, read from the reference result file.

    Returns:
        dict with per-field equality, the differing values, and ``identical``.
    """
    checks: dict[str, Any] = {}
    diffs: dict[str, Any] = {}

    params_equal = set(new["best_params"]) == set(ref["best_params"]) and all(
        _same(new["best_params"][k], ref["best_params"][k]) for k in ref["best_params"]
    )
    checks["best_params"] = params_equal
    if not params_equal:
        diffs["best_params"] = {"new": new["best_params"], "ref": ref["best_params"]}

    for key in ("best_fitness", "evaluations"):
        ok = _same(new[key], ref[key])
        checks[key] = ok
        if not ok:
            diffs[key] = {"new": new[key], "ref": ref[key]}

    cm_ok = new["test_metrics"].get("confusion_matrix") == ref["test_metrics"].get("confusion_matrix")
    checks["confusion_matrix"] = cm_ok
    if not cm_ok:
        diffs["confusion_matrix"] = {"new": new["test_metrics"].get("confusion_matrix"),
                                     "ref": ref["test_metrics"].get("confusion_matrix")}
    for k in METRIC_KEYS:
        if k in ref["test_metrics"]:
            ok = _same(new["test_metrics"].get(k), ref["test_metrics"][k])
            checks[f"test_{k}"] = ok
            if not ok:
                diffs[f"test_{k}"] = {"new": new["test_metrics"].get(k), "ref": ref["test_metrics"][k]}

    return {"checks": checks, "differences": diffs, "identical": all(checks.values())}


def _reference(results_dir: str, pipeline: str, model: str) -> dict[str, Any] | None:
    if pipeline == "b":
        ref = latest_result(results_dir, f"phase2_0c_ga_b_{model}")
        if ref is None:
            return None
        return {
            "file": ref["_source_file"],
            "best_params": ref["best_params"],
            "best_fitness": ref["best_fitness_cv_f1_suspicious"],
            "evaluations": ref["total_evaluations"],
            "test_metrics": ref["test_metrics"],
            "ga_seconds": ref.get("timings_seconds", {}).get("ga_optimization", ref.get("elapsed_seconds")),
        }
    ref = latest_result(results_dir, f"phase1_6_ga_{model}_pso")
    if ref is None:
        return None
    return {
        "file": ref["_source_file"],
        "best_params": ref["best_params"],
        "best_fitness": ref["best_fitness_cv_accuracy"],
        "evaluations": ref["total_evaluations"],
        "test_metrics": ref["test_metrics"],
        "ga_seconds": ref.get("timings_seconds", {}).get("ga_optimization"),
    }


def check_one(cfg: dict[str, Any], pipeline: str, model: str, data: dict[str, Any]) -> dict[str, Any]:
    """Run one full GA with the speed settings and compare it with its reference."""
    results_dir = cfg.get("paths", {}).get("results", "results/")
    ref = _reference(results_dir, pipeline, model)

    if pipeline == "b":
        cfg_ga = get_pipeline_b_ga_cfg(cfg)
        X_ga, y_ga = data["X_train_natural"], data["y_train_natural"]
        ga_kw: dict[str, Any] = {"pipeline": "pipeline_b", "train_index_hash": hash_index(X_ga.index)}
    else:
        cfg_ga = cfg
        X_ga, y_ga = data["X_train"], data["y_train"]
        ga_kw = {"feature_set": "pso"}

    t0 = time.perf_counter()
    res = run_ga(model_name=model, X_train=X_ga, y_train=y_ga, cfg=cfg_ga, record_timing=True, **ga_kw)
    ga_seconds = time.perf_counter() - t0

    if pipeline == "b":
        ev = evaluate_ga_ladder(model, res["best_params"], data["X_train"], data["y_train"],
                                data["X_test"], data["y_test"], "b", cfg_ga)
    else:
        ev = evaluate_ga_on_test(model, res["best_params"], data["X_train"], data["y_train"],
                                 data["X_test"], data["y_test"], cfg, feature_set="pso")

    new = {"best_params": res["best_params"], "best_fitness": res["best_fitness"],
           "evaluations": res["evaluations"], "test_metrics": ev["metrics"]}
    out: dict[str, Any] = {
        "pipeline": pipeline, "model": model,
        "best_params": res["best_params"], "best_fitness": res["best_fitness"],
        "evaluations": res["evaluations"], "unique_evaluations": res["unique_evaluations"],
        "n_workers": res["n_workers"], "reuse_duplicates": res["reuse_duplicates"],
        "fold_setup_seconds": res["fold_setup_seconds"],
        "ga_seconds": ga_seconds,
        "test_metrics": {k: ev["metrics"].get(k) for k in (*METRIC_KEYS, "confusion_matrix")},
        "eval_timing_summary": summarise_eval_timings(res["eval_timings"]),
    }
    if ref is not None:
        out["reference"] = {k: ref[k] for k in ("file", "ga_seconds", "evaluations")}
        out["comparison"] = compare_runs(new, ref)
        if ref["ga_seconds"]:
            out["speedup"] = float(ref["ga_seconds"]) / ga_seconds
    return out


def format_markdown(payload: dict[str, Any]) -> str:
    """Render the speed check as Markdown."""
    lines = [
        "# GA speed check (Phase 2.2)", "",
        (f"Generated {payload['timestamp_utc']} (UTC); {payload['n_workers']} workers, "
         f"reuse_duplicates={payload['reuse_duplicates']}. Full budget (population 50, 20 generations, "
         "5-fold). Reference = latest committed full run (2026-11-30, serial)."), "",
        "| Pipeline | Model | Before | After | Speed-up | Evals (unique) | Same result |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in payload["runs"]:
        before = r.get("reference", {}).get("ga_seconds")
        same = r.get("comparison", {}).get("identical")
        lines.append(
            f"| {r['pipeline'].upper()} | {r['model']} | "
            f"{(before or 0) / 60:.1f} min | {r['ga_seconds'] / 60:.1f} min | "
            f"{r.get('speedup', float('nan')):.2f}x | {r['evaluations']} ({r['unique_evaluations']}) | "
            f"{'**yes**' if same else '**NO**' if same is False else 'no reference'} |")
    tot_b = sum(r.get("reference", {}).get("ga_seconds") or 0 for r in payload["runs"])
    tot_a = sum(r["ga_seconds"] for r in payload["runs"])
    lines.append(f"| **all** | | **{tot_b / 60:.1f} min** | **{tot_a / 60:.1f} min** | "
                 f"**{tot_b / tot_a if tot_a else float('nan'):.2f}x** | | |")

    diffs = [r for r in payload["runs"] if r.get("comparison") and not r["comparison"]["identical"]]
    lines += ["", "## Differences", ""]
    if not diffs:
        lines.append("None: every run reproduced its reference exactly (best hyperparameters, best CV "
                     "fitness, evaluation count, test confusion matrix and metrics).")
    for r in diffs:
        lines.append(f"- **{r['pipeline'].upper()} {r['model']}**: {r['comparison']['differences']}")
    return "\n".join(lines) + "\n"


def run_speed_check(
    cfg: dict[str, Any],
    pipelines: tuple[str, ...] = ("b", "a"),
    models: tuple[str, ...] = MODELS,
    write: bool = True,
) -> dict[str, Any]:
    """Run the full-budget speed check and write ``results/phase2_2_speed_check_<ts>``."""
    runs: list[dict[str, Any]] = []
    for pipeline in pipelines:
        data = build_pipeline_b_data(cfg) if pipeline == "b" else build_pipeline_a_data(cfg, feature_set="pso")
        for model in models:
            print(f"[speed check] pipeline {pipeline.upper()} / {model} ...", flush=True)
            r = check_one(cfg, pipeline, model, data)
            verdict = r.get("comparison", {}).get("identical")
            print(f"    {r['ga_seconds'] / 60:.1f} min, speed-up {r.get('speedup', float('nan')):.2f}x, "
                  f"identical={verdict}", flush=True)
            runs.append(r)

    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "n_workers": resolve_n_workers(cfg.get("ga", {})),
        "reuse_duplicates": bool(cfg.get("ga", {}).get("reuse_duplicates", True)),
        "runs": runs,
        "all_identical": all(r.get("comparison", {}).get("identical", False) for r in runs),
    }
    if write:
        out = write_results("phase2_2", "speed_check", payload, cfg,
                            {"total": sum(r["ga_seconds"] for r in runs)})
        out.with_suffix(".md").write_text(format_markdown(payload), encoding="utf-8")
        print(f"Results written to: {out} and {out.with_suffix('.md')}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the faster GA reproduces earlier results (Phase 2.2).")
    parser.add_argument("--pipelines", nargs="+", choices=("b", "a"), default=["b", "a"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--workers", type=int, default=None,
                        help="Override ga.n_workers (0 = one per CPU core).")
    parser.add_argument("--no-write", action="store_true", help="Print only; write no result file.")
    args = parser.parse_args()
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.workers is not None:
        cfg["ga"]["n_workers"] = args.workers
    payload = run_speed_check(cfg, tuple(args.pipelines), tuple(args.models), write=not args.no_write)
    print()
    print(format_markdown(payload))


if __name__ == "__main__":
    main()
