"""Phase 2.4: do PSO and GA earn their place? (lean ablation, XGBoost only)

Same-budget comparison on Pipeline B without the token columns (the headline
since 2026-12-01). Every tuned arm gets the same number of fitness evaluations
as GA requested (about 663), the same stratified 5-fold CV with fold-wise
SMOTE, and the same suspicious-class F1 fitness.

    Feature selection     x   Hyperparameter search
    PSO (26 features)         GA (paper: pop 50 x 20 gen)
    none (all 45)             random search (same budget)
                              none (Table 5 defaults)

Paper reference: El-Attar et al., Cryptography 2025, 9, 63. The paper claims
PSO feature selection (Section 4.2.3) and GA tuning (Section 4.3) improve
results but compares neither with a simpler alternative at equal budget.
PLAN 2.4: "State plainly if PSO/GA do not win."

Choice of "best" uses inner-CV F1 only; test results are reported for all
arms with paired bootstrap intervals against PSO + GA.

Usage:
    python -m src.ablation
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.accuracy import bootstrap_f1, report_metrics
from src.data import (
    TokenFrequencyEncoder,
    load_raw,
    normalise_column_name,
    split_columns,
)
from src.evaluate import write_results
from src.ga import (
    BatchEvaluator,
    GAFitness,
    build_tuned_model,
    decode_individual,
    resolve_n_workers,
    run_ga,
)
from src.models import fit_predict_scores
from src.pipeline_b import (
    build_pipeline_b_data,
    get_pipeline_b_cfg,
    get_pipeline_b_ga_cfg,
)
from src.preprocess import (
    apply_scaler,
    apply_smote,
    clean_missing,
    fit_scaler,
    split_stratified,
)
from src.pso import hash_index

MODEL = "xgboost"


def build_b_all_features(cfg: dict[str, Any], exclude: list[str]) -> dict[str, Any]:
    """Pipeline B data with every candidate feature (no PSO), minus ``exclude``.

    Same steps as ``build_pipeline_b_data``: clean, stratified split, token
    encoder and scaler fitted on train only, SMOTE on train only.
    """
    cfg_b = get_pipeline_b_cfg(cfg)
    df, _ = load_raw(cfg_b)
    X_raw, y_raw, meta = split_columns(df, cfg_b)
    X_clean, y_clean, _, _ = clean_missing(X_raw, y_raw, meta, cfg_b)
    X_tr_raw, X_te_raw, y_tr, y_te = split_stratified(X_clean, y_clean, cfg_b)
    enc = TokenFrequencyEncoder(columns=cfg_b.get("data", {}).get("categorical_columns", []))
    X_tr_enc = enc.fit_transform(X_tr_raw)
    X_te_enc = enc.transform(X_te_raw)
    scaler = fit_scaler(X_tr_enc)
    X_tr = apply_scaler(scaler, X_tr_enc).drop(columns=exclude)
    X_te = apply_scaler(scaler, X_te_enc).drop(columns=exclude)
    X_res, y_res, _, _ = apply_smote(X_tr, y_tr, cfg_b)
    return {"X_train": X_res, "y_train": y_res, "X_train_natural": X_tr, "y_train_natural": y_tr,
            "X_test": X_te, "y_test": y_te}


def random_search(
    model: str, X: pd.DataFrame, y: pd.Series, cfg_ga: dict[str, Any], n_evals: int, seed: int
) -> dict[str, Any]:
    """Uniform random search over GA's gene bounds with the same fitness and budget.

    Candidates are drawn exactly like GA's initial population (uniform within
    each gene's bounds, then decoded). Returns the best by CV fitness (first
    on ties, i.e. earliest drawn).
    """
    specs = cfg_ga["ga"]["search_spaces"][model]
    rng = random.Random(seed)
    individuals = [[rng.uniform(*spec["bounds"]) for spec in specs] for _ in range(n_evals)]
    fitness = GAFitness(model, X, y, specs, cfg_ga)
    t0 = time.perf_counter()
    with BatchEvaluator(fitness, n_workers=resolve_n_workers(cfg_ga["ga"]), reuse_duplicates=True) as ev:
        scores = [f[0] for f in ev.map(None, individuals)]
        unique = ev.unique_evaluations
    best = int(np.argmax(scores))
    return {"best_params": decode_individual(individuals[best], specs), "best_fitness": float(scores[best]),
            "evaluations": n_evals, "unique_evaluations": unique, "search_seconds": time.perf_counter() - t0}


def default_cv_f1(model: str, X: pd.DataFrame, y: pd.Series, cfg_ga: dict[str, Any]) -> float:
    """Inner-CV F1 of the untuned model (Table 5 defaults), same folds as GA."""
    fitness = GAFitness(model, X, y, cfg_ga["ga"]["search_spaces"][model], cfg_ga)
    return fitness.evaluate_params({})[0]


def run_ablation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the 2 x 3 ablation and write ``results/phase2_4_ablation_<ts>.{json,md}``."""
    t_start = time.perf_counter()
    cfg_ga = get_pipeline_b_ga_cfg(cfg)
    seed = int(cfg.get("seed", 42))
    token_cols = [normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])]

    sets = {
        "PSO": (build_pipeline_b_data(cfg, exclude_columns=token_cols, pso_pipeline="pipeline_b_no_token"),
                "pipeline_b_no_token"),
        "all features": (build_b_all_features(cfg, token_cols), "pipeline_b_no_token_allfeat"),
    }

    arms: dict[str, dict[str, Any]] = {}
    budget = None
    for fs_name, (data, ns) in sets.items():
        X, y = data["X_train_natural"], data["y_train_natural"]
        y_test = np.asarray(data["y_test"], dtype=int)

        print(f"[ablation] {fs_name}: GA ...", flush=True)
        t0 = time.perf_counter()
        ga = run_ga(MODEL, X, y, cfg_ga, pipeline=ns, train_index_hash=hash_index(X.index))
        ga_sec = time.perf_counter() - t0
        budget = budget or ga["evaluations"]

        print(f"[ablation] {fs_name}: random search ({budget} evaluations) ...", flush=True)
        rs = random_search(MODEL, X, y, cfg_ga, budget, seed)

        tuned = {
            "GA": (ga["best_params"], ga["best_fitness"], ga["evaluations"], ga.get("cached", False), ga_sec),
            "random search": (rs["best_params"], rs["best_fitness"], rs["evaluations"], False, rs["search_seconds"]),
            "defaults": ({}, default_cv_f1(MODEL, X, y, cfg_ga), 1, False, 0.0),
        }
        for search, (params, cv_f1, evals, cached, secs) in tuned.items():
            pred, scores = fit_predict_scores(
                MODEL, build_tuned_model(MODEL, params, cfg_ga, None), data["X_train"], data["y_train"],
                data["X_test"])
            arms[f"{fs_name} + {search}"] = {
                "feature_selection": fs_name, "search": search, "n_features": X.shape[1],
                "best_params": params, "cv_f1": cv_f1, "evaluations": evals,
                "search_seconds": secs, "ga_cached": cached,
                "test": report_metrics(y_test, pred, scores), "_pred": pred, "_y": y_test,
            }

    ref = arms["PSO + GA"]["_pred"]
    for name, a in arms.items():
        a["bootstrap"] = bootstrap_f1(a.pop("_y"), a.pop("_pred"), None if name == "PSO + GA" else ref, seed=seed)

    best_cv = max(arms, key=lambda k: arms[k]["cv_f1"])
    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "model": MODEL, "feature_set": "pipeline_b_no_token", "budget_evaluations": budget,
        "arms": arms, "best_by_cv": best_cv, "pso_ga_wins_cv": best_cv == "PSO + GA",
        "wall_seconds": time.perf_counter() - t_start,
    }
    out = write_results("phase2_4", "ablation", payload, cfg, {"total": payload["wall_seconds"]})
    out.with_suffix(".md").write_text(format_markdown(payload), encoding="utf-8")
    print(f"Results written to: {out} and {out.with_suffix('.md')}")
    return payload


def format_markdown(payload: dict[str, Any]) -> str:
    """Render the ablation as Markdown."""
    lines = [
        "# Ablation: do PSO and GA earn their place? (Phase 2.4)", "",
        (f"Generated {payload['timestamp_utc']} (UTC). XGBoost on Pipeline B without the token columns. "
         f"Tuned arms get the same budget ({payload['budget_evaluations']} fitness evaluations), the same "
         "stratified 5-fold CV with fold-wise SMOTE and the same F1 fitness. Test: natural 1,533 / 270."), "",
        ("| Arm | Features | Inner-CV F1 | Test F1 [95% CI] | ΔF1 vs PSO+GA [95% CI] | PR-AUC | MCC "
         "| False alarms | Missed | Search time |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, a in payload["arms"].items():
        t, b = a["test"], a["bootstrap"]
        ref_f1 = payload["arms"]["PSO + GA"]["test"]["f1"]
        diff = "-" if name == "PSO + GA" else (
            f"{t['f1'] - ref_f1:+.4f} [{b['diff_lo']:+.4f}, {b['diff_hi']:+.4f}]")
        mark = " **(best CV)**" if name == payload["best_by_cv"] else ""
        secs = "cached" if a["ga_cached"] else f"{a['search_seconds'] / 60:.1f} min"
        lines.append(
            f"| {name}{mark} | {a['n_features']} | {a['cv_f1']:.4f} | {t['f1']:.4f} [{b['f1_lo']:.4f}, "
            f"{b['f1_hi']:.4f}] | {diff} | {t['pr_auc']:.4f} | {t['mcc']:.4f} | {t['fp']} | {t['fn']} | {secs} |")
    lines += ["", ("A difference whose interval includes 0 is not distinguishable from PSO + GA on this test "
                   "set (1,803 accounts, 270 suspicious).")]
    return "\n".join(lines) + "\n"


def main() -> None:
    argparse.ArgumentParser(description="Phase 2.4 lean ablation (XGBoost, Pipeline B no token).").parse_args()
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    payload = run_ablation(cfg)
    print()
    print(format_markdown(payload))


if __name__ == "__main__":
    main()
