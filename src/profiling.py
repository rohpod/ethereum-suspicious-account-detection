"""Phase 2.1: profile the leakage-safe Pipeline B, stage by stage.

Measures where Pipeline B's wall-clock time goes, so Phase 2.2 (speed) can be
ranked by measured share and Phase 2.5 can report a speed-up against it.
Plan: ``docs/PHASE2_1_PLAN.md``.

Paper reference: El-Attar et al., Cryptography 2025, 9, 63. The paper claims
efficiency and scalability but reports no runtimes (PLAN Section 3 item 11),
so there is no paper number to match. GA budget: population 50 and
20 generations (Section 4.3); Table 4 sums to 616 evaluations.

This module only measures. It never writes to ``results/cache/``:
- PSO runs uncached into a temporary cache file;
- GA runs with ``record_timing=True``, which bypasses the GA cache;
- the no-token variant only reads ``pso_pipeline_b_no_token.json``.

Usage:
    python -m src.profiling                 # reduced GA budget (~10-15 min)
    python -m src.profiling --full          # full GA budget too (~50 min more)
    python -m src.profiling --models xgboost svm
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import yaml
from imblearn import __version__ as imblearn_version
from sklearn.model_selection import train_test_split

from src.data import (
    TokenFrequencyEncoder,
    load_raw,
    normalise_column_name,
    split_columns,
)
from src.evaluate import write_results
from src.ga import run_ga
from src.models import (
    build_cart,
    build_isolation_forest,
    build_lof,
    build_svm,
    build_xgboost,
    fit_predict_scores,
)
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
from src.pso import hash_index, run_pso

GA_MODELS = ("xgboost", "isolation_forest", "svm")
DEFAULT_MODELS = ("xgboost", "svm", "isolation_forest", "cart", "lof")
EVAL_COMPONENTS = ("smote", "fit", "predict", "score", "other")
MODEL_BUILDERS = {
    "xgboost": build_xgboost,
    "svm": build_svm,
    "isolation_forest": build_isolation_forest,
    "cart": build_cart,
    "lof": build_lof,
}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def machine_info() -> dict[str, Any]:
    """Describe the machine and library versions the timings come from."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "imbalanced-learn": imblearn_version,
    }


def stage_shares(timings: dict[str, float]) -> dict[str, float]:
    """Return each stage's percentage of the summed time (sums to 100)."""
    total = float(sum(timings.values()))
    if total <= 0.0:
        return {k: 0.0 for k in timings}
    return {k: 100.0 * float(v) / total for k, v in timings.items()}


def summarise_eval_timings(
    records: list[dict[str, Any]],
    full_evaluations: int | None = None,
) -> dict[str, Any]:
    """Summarise per-evaluation GA timing records.

    Args:
        records: ``eval_timings`` list returned by ``run_ga(record_timing=True)``.
        full_evaluations: Evaluation count of a full GA run; when given, the
            full-run time is estimated as mean seconds per evaluation times it.

    Returns:
        dict with count, total/mean/median/p95/max seconds per evaluation,
        seconds and percentage share per component, duplicate evaluations
        (identical decoded hyperparameters evaluated more than once) and the
        optional full-run estimate.
    """
    if not records:
        return {"n_evaluations": 0}
    totals = np.array([float(r["total"]) for r in records])
    comp_seconds = {c: float(sum(float(r.get(c, 0.0)) for r in records)) for c in EVAL_COMPONENTS}
    keys = [json.dumps(r["params"], sort_keys=True) for r in records]
    n_unique = len(set(keys))
    out: dict[str, Any] = {
        "n_evaluations": len(records),
        "total_seconds": float(totals.sum()),
        "mean_seconds": float(totals.mean()),
        "median_seconds": float(np.median(totals)),
        "p95_seconds": float(np.percentile(totals, 95)),
        "max_seconds": float(totals.max()),
        "component_seconds": comp_seconds,
        "component_share_pct": stage_shares(comp_seconds),
        "unique_param_sets": n_unique,
        "duplicate_evaluations": len(records) - n_unique,
    }
    if full_evaluations is not None:
        out["full_evaluations"] = int(full_evaluations)
        out["estimated_full_seconds"] = float(totals.mean()) * int(full_evaluations)
    return out


def latest_result(results_dir: Path | str, prefix: str) -> dict[str, Any] | None:
    """Load the newest ``<prefix>_<timestamp>.json`` result (logbooks excluded)."""
    files = sorted(
        p for p in Path(results_dir).glob(f"{prefix}_*.json")
        if not p.name.endswith("_logbook.json")
    )
    if not files:
        return None
    with open(files[-1], "r", encoding="utf-8") as f:
        data = json.load(f)
    data["_source_file"] = files[-1].name
    return data


class StageTimer:
    """Accumulate named wall-clock timings: ``with timer("name"): ...``."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._name: str | None = None
        self._t0 = 0.0

    def __call__(self, name: str) -> StageTimer:
        self._name = name
        return self

    def __enter__(self) -> Self:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._name is not None
        self.timings[self._name] = self.timings.get(self._name, 0.0) + (
            time.perf_counter() - self._t0
        )


# ---------------------------------------------------------------------------
# Profiling stages
# ---------------------------------------------------------------------------


def profile_data_and_pso(cfg: dict[str, Any]) -> dict[str, Any]:
    """Time each Pipeline B data stage and an uncached PSO run.

    Mirrors ``build_pipeline_b_data`` step for step. PSO writes only to a
    temporary file; its selection is compared with the committed cache.
    """
    cfg_b = get_pipeline_b_cfg(cfg)
    timer = StageTimer()

    with timer("load_raw"):
        df, _ = load_raw(cfg_b)
        X_raw, y_raw, meta_raw = split_columns(df, cfg_b)
    with timer("clean"):
        X_clean, y_clean, _, _ = clean_missing(X_raw, y_raw, meta_raw, cfg_b)
    with timer("split"):
        X_tr_raw, X_te_raw, y_tr, y_te = split_stratified(X_clean, y_clean, cfg_b)
    with timer("token_encode"):
        enc = TokenFrequencyEncoder(columns=cfg_b.get("data", {}).get("categorical_columns", []))
        X_tr_enc = enc.fit_transform(X_tr_raw)
        X_te_enc = enc.transform(X_te_raw)
    with timer("scale"):
        scaler = fit_scaler(X_tr_enc)
        X_tr_sc = apply_scaler(scaler, X_tr_enc)
        X_te_sc = apply_scaler(scaler, X_te_enc)

    with tempfile.TemporaryDirectory() as tmp, timer("pso_uncached"):
        pso = run_pso(
            X_tr_sc, y_tr, cfg_b, force=True,
            cache_path=Path(tmp) / "pso_profile.json",
            pipeline="pipeline_b", train_index_hash=hash_index(X_tr_sc.index),
        )
    selected = pso["selected_features"]

    with timer("smote_train"):
        X_tr_res, y_tr_res, _, _ = apply_smote(X_tr_sc[selected], y_tr, cfg_b)

    cache_file = Path(cfg_b.get("paths", {}).get("results", "results/")) / "cache" / "pso_pipeline_b.json"
    cached_sel = None
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            cached_sel = json.load(f).get("result", {}).get("selected_features")

    return {
        "timings": timer.timings,
        "pso": {
            "evaluations": pso["evaluations"],
            "n_selected": pso["n_selected"],
            "best_rmse": pso["best_rmse"],
            "seconds_per_evaluation": timer.timings["pso_uncached"] / max(1, pso["evaluations"]),
            "matches_committed_cache": cached_sel == selected if cached_sel is not None else None,
        },
        "shapes": {
            "train_natural": list(X_tr_sc[selected].shape),
            "train_smote": list(X_tr_res.shape),
            "test": list(X_te_sc[selected].shape),
        },
        "data": {
            "X_train_natural": X_tr_sc[selected], "y_train_natural": y_tr,
            "X_train": X_tr_res, "y_train": y_tr_res,
            "X_test": X_te_sc[selected], "y_test": y_te,
            "train_index_hash": hash_index(X_tr_sc[selected].index),
        },
    }


def profile_default_models(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, cfg: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Fit and predict each default model once; return fit/predict seconds."""
    out: dict[str, dict[str, float]] = {}
    for name in DEFAULT_MODELS:
        t: dict[str, float] = {}
        fit_predict_scores(name, MODEL_BUILDERS[name](cfg=cfg), X_train, y_train, X_test, timings=t)
        out[name] = {"fit": t["fit"], "predict": t["predict"], "total": t["fit"] + t["predict"]}
    return out


def xgboost_tree_method(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Report the tree method and thread count XGBoost actually used."""
    model = build_xgboost({"n_estimators": 2}, cfg)
    model.fit(X, y)
    try:
        conf = json.loads(model.get_booster().save_config())
        tree_method = conf["learner"]["gradient_booster"]["gbtree_train_param"]["tree_method"]
    except (KeyError, ValueError):
        tree_method = "unknown"
    return {"tree_method": tree_method, "n_jobs": model.get_params().get("n_jobs")}


def profile_svm_scaling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any],
    param_sets: dict[str, dict[str, Any]],
    fractions: tuple[float, ...] = (0.25, 0.5, 1.0),
) -> list[dict[str, Any]]:
    """Time SVC fits on stratified fractions of the training set."""
    seed = int(cfg.get("seed", 42))
    rows: list[dict[str, Any]] = []
    for label, params in param_sets.items():
        for frac in fractions:
            if frac < 1.0:
                X_s, _, y_s, _ = train_test_split(
                    X_train, y_train, train_size=frac, stratify=y_train, random_state=seed
                )
            else:
                X_s, y_s = X_train, y_train
            model = build_svm(params, cfg)
            t0 = time.perf_counter()
            model.fit(X_s, y_s)
            rows.append({
                "params": label, "C": model.C, "gamma": model.gamma,
                "fraction": frac, "rows": len(X_s),
                "fit_seconds": time.perf_counter() - t0,
                "support_vectors": int(model.n_support_.sum()),
            })
    return rows


def profile_ga(
    X_nat: pd.DataFrame,
    y_nat: pd.Series,
    cfg: dict[str, Any],
    models: tuple[str, ...],
    train_index_hash: str,
    pop: int | None,
    gen: int | None,
) -> dict[str, Any]:
    """Run Pipeline B's GA per model with per-evaluation timing (no cache use).

    ``pop``/``gen`` None means the full configured budget.
    """
    cfg_ga = get_pipeline_b_ga_cfg(cfg)
    results_dir = cfg.get("paths", {}).get("results", "results/")
    out: dict[str, Any] = {}
    for model in models:
        ref = latest_result(results_dir, f"phase2_0c_ga_b_{model}")
        full_evals = ref.get("total_evaluations") if ref else None
        wall0, cpu0 = time.perf_counter(), time.process_time()
        res = run_ga(
            model_name=model, X_train=X_nat, y_train=y_nat, cfg=cfg_ga,
            pop_size_override=pop, n_gen_override=gen,
            pipeline="pipeline_b", train_index_hash=train_index_hash,
            record_timing=True,
        )
        wall = time.perf_counter() - wall0
        cpu = time.process_time() - cpu0
        summary = summarise_eval_timings(res["eval_timings"], full_evaluations=full_evals)
        summary.update({
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "cpu_wall_ratio": cpu / wall if wall > 0 else 0.0,
            "population": pop or cfg_ga["ga"]["population"],
            "generations": gen or cfg_ga["ga"]["generations"],
            "cv_folds": cfg_ga["ga"]["cv_folds"],
            "best_fitness": res["best_fitness"],
            "reference_run": {
                "file": ref.get("_source_file") if ref else None,
                "evaluations": full_evals,
                "elapsed_seconds": ref.get("elapsed_seconds") if ref else None,
            },
            "slowest_evaluations": sorted(
                ({"params": r["params"], "seconds": r["total"]} for r in res["eval_timings"]),
                key=lambda r: -r["seconds"],
            )[:5],
        })
        out[model] = summary
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(sec: float | None) -> str:
    if sec is None:
        return "n/a"
    if sec >= 60:
        return f"{sec / 60:.1f} min"
    return f"{sec:.2f} s" if sec >= 0.1 else f"{sec * 1000:.1f} ms"


def format_markdown(payload: dict[str, Any]) -> str:
    """Render the profile payload as a Markdown report."""
    m = payload["machine"]
    lines = [
        "# Pipeline B profile (Phase 2.1)", "",
        (f"Generated {payload['timestamp_utc']} (UTC) on {m['processor']}, {m['cpu_count']} cores, "
         f"Python {m['python']}, scikit-learn {m['scikit-learn']}, XGBoost {m['xgboost']}. "
         "One machine, one run: treat small differences as noise."), "",
        "## 1. Full Pipeline B run: where the time goes", "",
        ("GA rows are the measured wall time of the latest full GA run (`phase2_0c_ga_b_*`); "
         "data, PSO and default-model rows are measured in this profile. Where no full run exists, "
         "the reduced-budget extrapolation is used and marked (est.)."), "",
        "| Stage | Seconds | Share |", "|---|---:|---:|",
    ]
    est = payload["estimated_full_run"]
    for k, v in sorted(est["seconds"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {_fmt(v)} | {est['share_pct'][k]:.1f}% |")
    lines.append(f"| **total** | **{_fmt(sum(est['seconds'].values()))}** | 100% |")

    d = payload["data_and_pso"]
    lines += ["", "## 2. Data stages and PSO", "", "| Stage | Time |", "|---|---:|"]
    for k, v in d["timings"].items():
        lines.append(f"| {k} | {_fmt(v)} |")
    p = d["pso"]
    lines += ["", (f"PSO: {p['evaluations']} fitness evaluations, {_fmt(p['seconds_per_evaluation'])} each; "
                   f"{p['n_selected']} features selected; same selection as the committed cache: "
                   f"**{p['matches_committed_cache']}**."),
              (f"Shapes: natural train {d['shapes']['train_natural']}, SMOTE train {d['shapes']['train_smote']}, "
               f"test {d['shapes']['test']}.")]

    lines += ["", "## 3. Default models (fit + predict on the full training set)", "",
              "| Model | With token column: fit | predict | Without token columns: fit | predict |",
              "|---|---:|---:|---:|---:|"]
    dm, dn = payload["default_models"]["with_token"], payload["default_models"]["no_token"]
    for k in DEFAULT_MODELS:
        lines.append(f"| {k} | {_fmt(dm[k]['fit'])} | {_fmt(dm[k]['predict'])} | "
                     f"{_fmt(dn[k]['fit'])} | {_fmt(dn[k]['predict'])} |")
    lines.append(f"\nFeature counts: {payload['default_models']['n_features']}.")

    lines += ["", "## 4. GA fitness: where each evaluation's time goes", "",
              ("| Model | Budget | Evals | Mean / eval | Median | p95 | SMOTE | Fit | Predict | Score+other "
               "| Duplicate evals | CPU / wall | Extrapolated full run | Measured full run |"),
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, g in payload["ga"].items():
        sh = g["component_share_pct"]
        lines.append(
            f"| {k} | pop {g['population']} x {g['generations']} gen, {g['cv_folds']}-fold | "
            f"{g['n_evaluations']} | {_fmt(g['mean_seconds'])} | {_fmt(g['median_seconds'])} | "
            f"{_fmt(g['p95_seconds'])} | {sh['smote']:.1f}% | {sh['fit']:.1f}% | {sh['predict']:.1f}% | "
            f"{sh['score'] + sh['other']:.1f}% | {g['duplicate_evaluations']} | {g['cpu_wall_ratio']:.2f} | "
            f"{_fmt(g.get('estimated_full_seconds'))} | {_fmt(g['reference_run']['elapsed_seconds'])} |")
    lines += ["", ("\"CPU / wall\" is process CPU time divided by wall time during GA. It overstates useful "
                   "parallelism: with pandas DataFrame input, Isolation Forest shows about 5 here but runs "
                   "no faster than with a NumPy array (1.0), so treat values above 1 as an upper bound."),
              ("\"Extrapolated full run\" is mean seconds per evaluation times the full run's evaluation "
               "count. A reduced GA mostly samples random hyperparameters, so it can differ a lot from a "
               "converged full run; compare the two columns."),
              "\"Duplicate evals\" counts evaluations of a hyperparameter set already evaluated."]

    lines += ["", "## 5. SVM fit time vs training-set size", "",
              "| Params | C | gamma | Rows | Fit | Support vectors |", "|---|---:|---:|---:|---:|---:|"]
    for r in payload["svm_scaling"]:
        lines.append(f"| {r['params']} | {r['C']:.4g} | {r['gamma']:.4g} | {r['rows']:,} | "
                     f"{_fmt(r['fit_seconds'])} | {r['support_vectors']:,} |")

    x = payload["xgboost"]
    lines += ["", "## 6. XGBoost settings in effect", "",
              (f"tree_method = `{x['tree_method']}`, n_jobs = `{x['n_jobs']}` "
               "(None = library default, all cores).")]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_profile(
    cfg: dict[str, Any],
    models: tuple[str, ...] = GA_MODELS,
    pop: int | None = 10,
    gen: int | None = 2,
    write: bool = True,
) -> dict[str, Any]:
    """Profile Pipeline B and write ``results/phase2_1_profile_<ts>.{json,md}``."""
    t_start = time.perf_counter()
    print("[1/5] Data stages and uncached PSO ...")
    dp = profile_data_and_pso(cfg)
    data = dp.pop("data")
    cfg_b = get_pipeline_b_cfg(cfg)

    print("[2/5] Default models, with and without the token columns ...")
    with_token = profile_default_models(data["X_train"], data["y_train"], data["X_test"], cfg_b)
    token_cols = [normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])]
    nt = build_pipeline_b_data(cfg, exclude_columns=token_cols, pso_pipeline="pipeline_b_no_token")
    no_token = profile_default_models(nt["X_train"], nt["y_train"], nt["X_test"], cfg_b)

    print("[3/5] XGBoost settings ...")
    xgb_info = xgboost_tree_method(data["X_train"], data["y_train"], cfg_b)

    print("[4/5] SVM fit time vs training size ...")
    svm_ref = latest_result(cfg.get("paths", {}).get("results", "results/"), "phase2_0c_ga_b_svm")
    param_sets: dict[str, dict[str, Any]] = {"default": {}}
    if svm_ref:
        param_sets["GA best (B)"] = svm_ref["best_params"]
    svm_rows = profile_svm_scaling(data["X_train"], data["y_train"], cfg_b, param_sets)

    budget = "full" if pop is None else f"pop {pop} x {gen} gen"
    print(f"[5/5] GA with per-evaluation timing ({budget}) for {', '.join(models)} ...")
    ga = profile_ga(data["X_train_natural"], data["y_train_natural"], cfg, models,
                    data["train_index_hash"], pop, gen)

    est_seconds: dict[str, float] = {
        "data stages (load to SMOTE)": sum(v for k, v in dp["timings"].items() if k != "pso_uncached"),
        "PSO": dp["timings"]["pso_uncached"],
        "default models (5)": sum(v["total"] for v in with_token.values()),
    }
    for k, g in ga.items():
        measured = g["reference_run"]["elapsed_seconds"]
        if pop is None:
            est_seconds[f"GA {k}"] = g["wall_seconds"]
        elif measured:
            est_seconds[f"GA {k}"] = float(measured)
        else:
            est_seconds[f"GA {k} (est.)"] = g.get("estimated_full_seconds") or g["total_seconds"]

    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "machine": machine_info(),
        "ga_budget": budget,
        "data_and_pso": dp,
        "default_models": {
            "with_token": with_token,
            "no_token": no_token,
            "n_features": {"with_token": data["X_train"].shape[1], "no_token": nt["X_train"].shape[1]},
        },
        "xgboost": xgb_info,
        "svm_scaling": svm_rows,
        "ga": ga,
        "estimated_full_run": {"seconds": est_seconds, "share_pct": stage_shares(est_seconds)},
        "profile_wall_seconds": time.perf_counter() - t_start,
    }
    if write:
        name = "profile" if pop is not None else "profile_full"
        out = write_results("phase2_1", name, payload, cfg, {"total": payload["profile_wall_seconds"]})
        md = out.with_suffix(".md")
        md.write_text(format_markdown(payload), encoding="utf-8")
        payload["out_files"] = [str(out), str(md)]
        print(f"Results written to: {out} and {md}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Pipeline B stage by stage (Phase 2.1).")
    parser.add_argument("--full", action="store_true",
                        help="Run GA at the full configured budget (about 50 min) instead of pop 10 x 2 gen.")
    parser.add_argument("--models", nargs="+", choices=GA_MODELS, default=list(GA_MODELS),
                        help="GA models to profile.")
    parser.add_argument("--pop", type=int, default=10, help="Reduced GA population (ignored with --full).")
    parser.add_argument("--gen", type=int, default=2, help="Reduced GA generations (ignored with --full).")
    args = parser.parse_args()

    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pop, gen = (None, None) if args.full else (args.pop, args.gen)
    payload = run_profile(cfg, models=tuple(args.models), pop=pop, gen=gen)
    print()
    print(format_markdown(payload))


if __name__ == "__main__":
    main()
