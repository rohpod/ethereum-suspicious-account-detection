"""External test: does the paper's method (Pipeline B) work on the Elliptic Bitcoin dataset?

Reference:
- El-Attar et al., "An Optimized Framework for Detecting Suspicious Accounts
  in the Ethereum Blockchain Network", Cryptography 2025, 9, 63.
- Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with Graph
  Convolutional Networks for Financial Forensics", KDD '19 Workshop (2019).
- docs/ELLIPTIC.md (protocol, assumptions, results).

The Ethereum model cannot be reused (different features), so the METHOD is
rebuilt from scratch on Elliptic, leakage-safe as in Pipeline B:

1. Labelled transactions only; illicit (class "1") -> 1, licit (class "2") -> 0.
2. Split first: temporal (train time steps 1-34, test 35-49) or stratified
   random 80/20. The time step is never a model input.
3. z-score scaler fit on train only.
4. PSO feature selection on train only (Pipeline B PSO config, SMOTE inside the
   CV folds). Fitness uses a stratified train subsample for speed (assumption).
5. Arms, each scored once on the natural test set:
   xgb_all (defaults, all features), xgb_pso (defaults, PSO features),
   xgb_pso_ga (PSO + Pipeline B GA), rf_all (Random Forest defaults, natural
   train), xgb_all_nosmote (diagnostic). SMOTE on train only for XGBoost arms.

Run: python -m src.elliptic [--split temporal|random|all] [--force]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import __version__ as xgboost_version

from src.evaluate import compute_metrics, write_results
from src.ga import run_ga, write_logbook_csv
from src.models import build_xgboost, fit_predict_scores
from src.pipeline_b import get_pipeline_b_cfg, get_pipeline_b_ga_cfg
from src.preprocess import apply_scaler, apply_smote, fit_scaler
from src.pso import hash_index, make_rmse_fitness, run_pso

N_LOCAL = 93  # local features after the time step (Weber et al.: 94 local incl. time step)
N_AGG = 72  # aggregated features
SPLITS = ("temporal", "random")
ARMS = ("xgb_all", "xgb_pso", "xgb_pso_ga", "rf_all", "xgb_all_nosmote")
ARM_LABELS = {
    "xgb_all": "(a) XGBoost defaults, all features",
    "xgb_pso": "(b) XGBoost defaults, PSO features",
    "xgb_pso_ga": "(c) PSO + GA-tuned XGBoost (method)",
    "rf_all": "(d) Random Forest defaults, all features, no SMOTE",
    "xgb_all_nosmote": "(e) XGBoost defaults, all features, no SMOTE",
}


def feature_columns() -> list[str]:
    """Names for the 165 anonymised Elliptic features (raw file has no header)."""
    local = [f"local_{i:02d}" for i in range(2, N_LOCAL + 2)]
    agg = [f"agg_{i:02d}" for i in range(1, N_AGG + 1)]
    return local + agg


def load_elliptic(
    cfg: dict[str, Any],
    features_path: Path | str | None = None,
    classes_path: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load labelled Elliptic transactions.

    Returns:
        (df, report): df is indexed by txId with columns ``time_step``, the 165
        features (float32) and ``y`` (1 = illicit, 0 = licit). Unknown-class
        rows are dropped.
    """
    ecfg = cfg["elliptic"]
    base = Path(ecfg["dir"])
    features_path = Path(features_path) if features_path else base / ecfg["features_file"]
    classes_path = Path(classes_path) if classes_path else base / ecfg["classes_file"]

    feats = feature_columns()
    names = ["txId", "time_step"] + feats
    dtypes: dict[str, Any] = {"txId": np.int64, "time_step": np.int64}
    dtypes.update({c: np.float32 for c in feats})
    X = pd.read_csv(features_path, header=None, names=names, dtype=dtypes)
    classes = pd.read_csv(classes_path, dtype={"txId": np.int64, "class": str})

    raw_counts = {str(k): int(v) for k, v in classes["class"].value_counts().items()}
    illicit = str(ecfg.get("illicit_label", "1"))
    licit = str(ecfg.get("licit_label", "2"))
    labelled = classes[classes["class"].isin([illicit, licit])].copy()
    labelled["y"] = (labelled["class"] == illicit).astype(np.int64)

    df = X.merge(labelled[["txId", "y"]], on="txId", how="inner", validate="one_to_one")
    df = df.set_index("txId")
    if df.index.has_duplicates:
        raise ValueError("Duplicate txId in Elliptic features file.")

    report = {
        "rows_features_file": len(X),
        "class_counts_raw": raw_counts,
        "rows_labelled": len(df),
        "illicit": int((df["y"] == 1).sum()),
        "licit": int((df["y"] == 0).sum()),
        "n_features": len(feats),
        "time_steps": [int(df["time_step"].min()), int(df["time_step"].max())],
        "missing_values": int(df[feats].isna().sum().sum()),
    }
    return df, report


def split_temporal(df: pd.DataFrame, train_max_step: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on time steps <= train_max_step, test on later steps."""
    train = df[df["time_step"] <= train_max_step]
    test = df[df["time_step"] > train_max_step]
    return train, test


def split_random(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified random split on the label."""
    train, test = train_test_split(df, test_size=test_size, stratify=df["y"], random_state=seed)
    return train.sort_index(), test.sort_index()


def make_split(df: pd.DataFrame, split: str, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ecfg = cfg["elliptic"]
    if split == "temporal":
        return split_temporal(df, int(ecfg["temporal_train_max_step"]))
    if split == "random":
        return split_random(df, float(ecfg["random_test_size"]), int(ecfg["seed"]))
    raise ValueError(f"Unknown split '{split}'.")


def stratified_subsample(X: pd.DataFrame, y: pd.Series, n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Stratified subsample of n rows (all rows if n is 0 or >= len(X))."""
    if not n or n >= len(X):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    order = np.argsort(X_sub.index.to_numpy())
    return X_sub.iloc[order], y_sub.iloc[order]


def bootstrap_f1(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """95% percentile bootstrap interval for positive-class F1 (resampling test rows)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    rng = np.random.default_rng(seed)
    f1s = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        t, p = yt[idx], yp[idx]
        tp = int(np.sum((t == 1) & (p == 1)))
        fp = int(np.sum((t == 0) & (p == 1)))
        fn = int(np.sum((t == 1) & (p == 0)))
        denom = 2 * tp + fp + fn
        f1s[i] = 2 * tp / denom if denom > 0 else 0.0
    return {
        "ci_low": float(np.percentile(f1s, 2.5)),
        "ci_high": float(np.percentile(f1s, 97.5)),
        "mean": float(np.mean(f1s)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def f1_by_time_step(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    steps: np.ndarray | pd.Series,
) -> list[dict[str, Any]]:
    """Illicit-class precision, recall and F1 for each time step."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    st = np.asarray(steps, dtype=int)
    rows: list[dict[str, Any]] = []
    for s in np.unique(st):
        m = st == s
        tp = int(np.sum((yt[m] == 1) & (yp[m] == 1)))
        fp = int(np.sum((yt[m] == 0) & (yp[m] == 1)))
        fn = int(np.sum((yt[m] == 1) & (yp[m] == 0)))
        denom = 2 * tp + fp + fn
        rows.append({
            "time_step": int(s),
            "n": int(m.sum()),
            "n_illicit": int(np.sum(yt[m] == 1)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp > 0 else 0.0,
            "recall": tp / (tp + fn) if tp + fn > 0 else 0.0,
            "f1": 2 * tp / denom if denom > 0 else 0.0,
        })
    return rows


def score_arm(
    name: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    scores: np.ndarray,
    steps_test: pd.Series,
    cfg: dict[str, Any],
    n_features: int,
    seconds: float,
    per_step: bool,
) -> dict[str, Any]:
    ecfg = cfg["elliptic"]
    metrics = compute_metrics(y_true=y_test, y_pred=y_pred, scores=scores)
    out = {
        "label": ARM_LABELS[name],
        "n_features": int(n_features),
        "metrics": metrics,
        "f1_bootstrap_95": bootstrap_f1(
            y_test, y_pred, int(ecfg["bootstrap_resamples"]), int(ecfg["bootstrap_seed"])
        ),
        "fit_predict_seconds": float(seconds),
    }
    if per_step:
        out["f1_by_time_step"] = f1_by_time_step(y_test, y_pred, steps_test)
    return out


def fit_xgb(params: dict[str, Any] | None, cfg: dict[str, Any], X_tr, y_tr, X_te) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.time()
    model = build_xgboost(params, cfg)
    y_pred, scores = fit_predict_scores("xgboost", model, X_tr, y_tr, X_te)
    return y_pred, scores, time.time() - t0


def run_split(
    df: pd.DataFrame,
    split: str,
    cfg: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Run all arms on one split. Returns a JSON-ready dict."""
    timings: dict[str, float] = {}
    ecfg = cfg["elliptic"]
    cfg_b = get_pipeline_b_cfg(cfg)
    cfg_ga = get_pipeline_b_ga_cfg(cfg)
    pipeline = f"elliptic_{split}"
    feats = feature_columns()

    t0 = time.time()
    train, test = make_split(df, split, cfg)
    if set(train.index) & set(test.index):
        raise AssertionError("Train and test share transactions.")
    X_train_raw = train[feats].astype(np.float64)
    X_test_raw = test[feats].astype(np.float64)
    y_train = train["y"].astype(int)
    y_test = test["y"].astype(int)

    scaler = fit_scaler(X_train_raw)
    X_train = apply_scaler(scaler, X_train_raw)
    X_test = apply_scaler(scaler, X_test_raw)
    timings["split_and_scale"] = time.time() - t0

    split_report = {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_class_counts": {0: int((y_train == 0).sum()), 1: int((y_train == 1).sum())},
        "test_class_counts": {0: int((y_test == 0).sum()), 1: int((y_test == 1).sum())},
        "train_time_steps": [int(train["time_step"].min()), int(train["time_step"].max())],
        "test_time_steps": [int(test["time_step"].min()), int(test["time_step"].max())],
        "time_step_overlap": sorted(set(train["time_step"]) & set(test["time_step"])) if split == "temporal" else "n/a (random split)",
    }

    # PSO on train only (stratified subsample for fitness speed)
    t0 = time.time()
    X_pso, y_pso = stratified_subsample(
        X_train, y_train, int(ecfg.get("pso_subsample", 0)), int(ecfg["seed"])
    )
    pso_result = run_pso(
        X_pso,
        y_pso,
        cfg_b,
        force=force,
        pipeline=pipeline,
        train_index_hash=hash_index(X_pso.index),
    )
    timings["pso"] = time.time() - t0
    selected = list(pso_result["selected_features"])
    if not selected:
        raise ValueError("PSO selected no features.")

    fitness = make_rmse_fitness(X_pso, y_pso, cfg_b)
    pso_report = {
        "pso_rows": len(X_pso),
        "pso_class_counts": {0: int((y_pso == 0).sum()), 1: int((y_pso == 1).sum())},
        "n_selected": len(selected),
        "selected_features": selected,
        "n_local_selected": sum(f.startswith("local_") for f in selected),
        "n_agg_selected": sum(f.startswith("agg_") for f in selected),
        "best_rmse": float(pso_result["best_rmse"]),
        "rmse_all_features": float(fitness(np.ones(X_pso.shape[1], dtype=bool))),
        "rmse_majority": float(np.sqrt(np.mean(y_pso.to_numpy() ** 2))),
        "evaluations": int(pso_result["evaluations"]),
    }

    # SMOTE on train only
    t0 = time.time()
    X_tr_all_s, y_tr_all_s, _, smote_all = apply_smote(X_train, y_train, cfg_b)
    X_tr_pso_s, y_tr_pso_s, _, smote_pso = apply_smote(X_train[selected], y_train, cfg_b)
    timings["smote"] = time.time() - t0
    for rep in (smote_all, smote_pso):
        rep.pop("paper_comparison", None)

    per_step = split == "temporal"
    steps_test = test["time_step"]
    arms: dict[str, Any] = {}

    y_pred, scores, sec = fit_xgb(None, cfg_b, X_tr_all_s, y_tr_all_s, X_test)
    arms["xgb_all"] = score_arm("xgb_all", y_test, y_pred, scores, steps_test, cfg, len(feats), sec, per_step)

    y_pred, scores, sec = fit_xgb(None, cfg_b, X_tr_pso_s, y_tr_pso_s, X_test[selected])
    arms["xgb_pso"] = score_arm("xgb_pso", y_test, y_pred, scores, steps_test, cfg, len(selected), sec, per_step)

    # GA on the NATURAL train set (PSO features), fold-wise SMOTE, f1_suspicious
    t0 = time.time()
    X_ga = X_train[selected]
    ga_result = run_ga(
        model_name="xgboost",
        X_train=X_ga,
        y_train=y_train,
        cfg=cfg_ga,
        feature_set="pso",
        force=force,
        verbose=True,
        pipeline=pipeline,
        train_index_hash=hash_index(X_ga.index),
    )
    timings["ga"] = time.time() - t0
    best_params = ga_result["best_params"]
    y_pred, scores, sec = fit_xgb(best_params, cfg_b, X_tr_pso_s, y_tr_pso_s, X_test[selected])
    arms["xgb_pso_ga"] = score_arm("xgb_pso_ga", y_test, y_pred, scores, steps_test, cfg, len(selected), sec, per_step)
    ga_report = {
        "best_params": best_params,
        "best_cv_f1_illicit": float(ga_result["best_fitness"]),
        "evaluations": int(ga_result["evaluations"]),
        "ga_elapsed_seconds": float(ga_result["elapsed_seconds"]),
        "cached": bool(ga_result.get("cached", False)),
        "logbook": ga_result["logbook"],
    }

    t0 = time.time()
    rf = RandomForestClassifier(random_state=int(ecfg["seed"]), n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test).astype(int)
    scores = rf.predict_proba(X_test)[:, 1]
    arms["rf_all"] = score_arm("rf_all", y_test, y_pred, scores, steps_test, cfg, len(feats), time.time() - t0, per_step)

    y_pred, scores, sec = fit_xgb(None, cfg_b, X_train, y_train, X_test)
    arms["xgb_all_nosmote"] = score_arm("xgb_all_nosmote", y_test, y_pred, scores, steps_test, cfg, len(feats), sec, per_step)

    return {
        "split": split,
        "pipeline_namespace": pipeline,
        "split_report": split_report,
        "pso": pso_report,
        "smote_report": {"all_features": smote_all, "pso_features": smote_pso},
        "ga": ga_report,
        "arms": arms,
        "timings_seconds": timings,
    }


def _fmt(v: Any) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def render_markdown(payload: dict[str, Any]) -> str:
    """Readable report of an ext_elliptic results payload."""
    lines = ["# Elliptic Bitcoin dataset: Pipeline B method test", ""]
    lines.append(f"Run timestamp (UTC): {payload.get('timestamp', 'n/a')}. Protocol and discussion: docs/ELLIPTIC.md.")
    lines.append("")
    d = payload["data_report"]
    lines.append(
        f"Labelled transactions: {d['rows_labelled']} ({d['illicit']} illicit, {d['licit']} licit); "
        f"{d['n_features']} features; time steps {d['time_steps'][0]}-{d['time_steps'][1]}."
    )
    lines.append("")
    for split, res in payload["splits"].items():
        s = res["split_report"]
        p = res["pso"]
        g = res["ga"]
        lines.append(f"## {split.capitalize()} split")
        lines.append("")
        lines.append(
            f"Train {s['train_rows']} rows ({s['train_class_counts'][1]} illicit), steps "
            f"{s['train_time_steps'][0]}-{s['train_time_steps'][1]}; test {s['test_rows']} rows "
            f"({s['test_class_counts'][1]} illicit), steps {s['test_time_steps'][0]}-{s['test_time_steps'][1]}."
        )
        lines.append(
            f"PSO: {p['n_selected']} of 165 features ({p['n_local_selected']} local, {p['n_agg_selected']} aggregated), "
            f"fitness on {p['pso_rows']} train rows; RMSE {p['best_rmse']:.4f} "
            f"(all features {p['rmse_all_features']:.4f}, always-licit {p['rmse_majority']:.4f})."
        )
        lines.append(
            f"GA: best CV illicit F1 {g['best_cv_f1_illicit']:.4f}, {g['evaluations']} evaluations, "
            f"params {g['best_params']}."
        )
        lines.append("")
        lines.append("| Arm | Features | Precision | Recall | F1 [95% CI] | PR-AUC | ROC-AUC | MCC | TP | FP | FN | TN |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARMS:
            a = res["arms"][arm]
            m = a["metrics"]
            ci = a["f1_bootstrap_95"]
            lines.append(
                f"| {a['label']} | {a['n_features']} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | {_fmt(m['pr_auc'])} | "
                f"{_fmt(m['roc_auc'])} | {m['mcc']:.3f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |"
            )
        lines.append("")
        if "f1_by_time_step" in res["arms"]["xgb_all"]:
            lines.append("Illicit F1 per test time step:")
            lines.append("")
            lines.append("| Step | Illicit | " + " | ".join(arm for arm in ARMS) + " |")
            lines.append("|---:|---:|" + "---:|" * len(ARMS))
            steps = res["arms"]["xgb_all"]["f1_by_time_step"]
            for i, row in enumerate(steps):
                vals = " | ".join(f"{res['arms'][arm]['f1_by_time_step'][i]['f1']:.3f}" for arm in ARMS)
                lines.append(f"| {row['time_step']} | {row['n_illicit']} | {vals} |")
            lines.append("")
        t = res["timings_seconds"]
        lines.append("Timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in t.items()))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Pipeline B's method on the Elliptic Bitcoin dataset.")
    parser.add_argument("--split", choices=["temporal", "random", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="Recompute PSO and GA, ignoring caches.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_start = time.time()
    df, data_report = load_elliptic(cfg)
    t_load = time.time() - t_start
    print(f"Loaded {data_report['rows_labelled']} labelled rows "
          f"({data_report['illicit']} illicit, {data_report['licit']} licit) in {t_load:.1f}s")

    splits = list(SPLITS) if args.split == "all" else [args.split]
    results: dict[str, Any] = {}
    timings: dict[str, float] = {"load": t_load}
    for split in splits:
        t0 = time.time()
        print(f"\n=== Split: {split} ===")
        results[split] = run_split(df, split, cfg, force=args.force)
        timings[f"{split}_total"] = time.time() - t0
    timings["total"] = time.time() - t_start

    payload = {
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost_version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data_report": data_report,
        "splits": results,
    }
    name = "all" if args.split == "all" else args.split
    out_file = write_results(phase="ext_elliptic", name=name, payload=payload, cfg=cfg, timings=timings)
    for split, res in results.items():
        log_path = out_file.with_name(f"{out_file.stem}_{split}_ga_logbook.csv")
        write_logbook_csv(res["ga"]["logbook"], log_path)
    payload["timestamp"] = out_file.stem.rsplit("_", 2)[-2] + "_" + out_file.stem.rsplit("_", 1)[-1]
    md_path = out_file.with_suffix(".md")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))
    print(f"\nResults: {out_file}\nReport: {md_path}")


if __name__ == "__main__":
    main()
