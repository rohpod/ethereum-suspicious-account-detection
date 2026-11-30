"""Build the JSON data behind the static demo site (``site/``).

Writes three files into ``site/data/``:

- ``summary.json``: headline numbers, read from the committed result files in
  ``results/`` (never hard-coded): paper vs Pipeline A vs Pipeline B, the
  no-token headline, the Phase 2.3 accuracy variants, the Phase 2.4 ablation,
  the Phase 2.2 speed-up and the final model's test metrics.
- ``accounts.json``: one record per test account of the final model
  (``src.final_model``): risk score, verdict, true label, outcome and the top
  feature contributions from XGBoost's native ``pred_contribs=True``.
- ``features.json``: plain-English labels for every feature column.

Privacy: real Ethereum addresses and dataset row indices are never written.
Accounts get anonymous IDs ("Test account #0001") in test-set order, and only
the values of each account's top contributing features are published.

Usage:
    python -m src.site_data
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from src.profiling import latest_result

SITE_DATA_DIR = Path("site/data")
TOP_K = 5
ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]{40}")

# Short plain-English labels. Descriptions follow the paper's Table A2
# (Appendix A) where its wording is clear; obvious slips in that table
# (for example "Total Ether sent to the account address") are reworded.
FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "avg_min_between_sent_tnx": ("Avg gap between sent txs", "Average time (in minutes) between sent transactions for the account."),
    "avg_min_between_received_tnx": ("Avg gap between received txs", "Average time (in minutes) between received transactions for the account."),
    "time_diff_between_first_and_last_mins": ("Account active span", "Time (in minutes) between the account's first and last transaction."),
    "sent_tnx": ("Transactions sent", "Total number of normal transactions sent."),
    "received_tnx": ("Transactions received", "Total number of normal transactions received."),
    "number_of_created_contracts": ("Contracts created", "Total number of contract-creation transactions."),
    "unique_received_from_addresses": ("Distinct senders", "Number of unique addresses the account received transactions from."),
    "unique_sent_to_addresses": ("Distinct recipients", "Number of unique addresses the account sent transactions to."),
    "min_value_received": ("Smallest Ether received", "Minimum value in Ether ever received."),
    "max_value_received": ("Largest Ether received", "Maximum value in Ether ever received."),
    "avg_val_received": ("Avg Ether received", "Average value in Ether ever received."),
    "min_val_sent": ("Smallest Ether sent", "Minimum value of Ether ever sent."),
    "max_val_sent": ("Largest Ether sent", "Maximum value of Ether ever sent."),
    "avg_val_sent": ("Avg Ether sent", "Average value of Ether ever sent from the account."),
    "min_value_sent_to_contract": ("Smallest Ether sent to a contract", "Minimum value of Ether sent to a contract."),
    "max_val_sent_to_contract": ("Largest Ether sent to a contract", "Maximum value of Ether sent to a contract."),
    "avg_value_sent_to_contract": ("Avg Ether sent to contracts", "Average value of Ether sent to contracts."),
    "total_transactions_including_tnx_to_create_contract": ("Total transactions", "Total number of transactions, including those that create contracts."),
    "total_ether_sent": ("Total Ether sent", "Total Ether sent from the account."),
    "total_ether_received": ("Total Ether received", "Total Ether received by the account."),
    "total_ether_sent_contracts": ("Total Ether sent to contracts", "Total Ether sent to contract addresses."),
    "total_ether_balance": ("Ether balance", "Ether balance after the recorded transactions."),
    "total_erc20_tnxs": ("ERC20 token transfers", "Total number of ERC20 token transfer transactions."),
    "erc20_total_ether_received": ("Total ERC20 value received", "Total value of ERC20 tokens received (the paper says 'in Ether')."),
    "erc20_total_ether_sent": ("Total ERC20 value sent", "Total value of ERC20 tokens sent (the paper says 'in Ether')."),
    "erc20_total_ether_sent_contract": ("ERC20 value sent to contracts", "Total value of ERC20 token transfers to contracts."),
    "erc20_uniq_sent_addr": ("Distinct ERC20 recipients", "Number of unique addresses that received ERC20 tokens from the account."),
    "erc20_uniq_rec_addr": ("Distinct ERC20 senders", "Number of unique addresses the account received ERC20 tokens from."),
    "erc20_uniq_sent_addr_1": ("Distinct ERC20 recipients (2nd column)", "A second 'unique ERC20 sent address' column in the Kaggle CSV; Table A2 lists only one."),
    "erc20_uniq_rec_contract_addr": ("Distinct ERC20 contracts received from", "Number of unique contract addresses the account received ERC20 tokens from."),
    "erc20_avg_time_between_sent_tnx": ("Avg gap between ERC20 sends", "Average time (in minutes) between ERC20 token sent transactions."),
    "erc20_avg_time_between_rec_tnx": ("Avg gap between ERC20 receipts", "Average time (in minutes) between ERC20 token received transactions."),
    "erc20_avg_time_between_rec_2_tnx": ("Avg gap between ERC20 receipts (2nd column)", "A second ERC20 receive-gap column in the Kaggle CSV; not in Table A2."),
    "erc20_avg_time_between_contract_tnx": ("Avg gap between ERC20 contract txs", "Average time (in minutes) between ERC20 contract transactions."),
    "erc20_min_val_rec": ("Smallest ERC20 value received", "Minimum value received in ERC20 token transactions."),
    "erc20_max_val_rec": ("Largest ERC20 value received", "Maximum value received in ERC20 token transactions."),
    "erc20_avg_val_rec": ("Avg ERC20 value received", "Average value received in ERC20 token transactions."),
    "erc20_min_val_sent": ("Smallest ERC20 value sent", "Minimum value sent in ERC20 token transactions."),
    "erc20_max_val_sent": ("Largest ERC20 value sent", "Maximum value sent in ERC20 token transactions."),
    "erc20_avg_val_sent": ("Avg ERC20 value sent", "Average value sent in ERC20 token transactions."),
    "erc20_min_val_sent_contract": ("Smallest ERC20 value sent to a contract", "Minimum value sent to contracts in ERC20 token transactions."),
    "erc20_max_val_sent_contract": ("Largest ERC20 value sent to a contract", "Maximum value sent to contracts in ERC20 token transactions."),
    "erc20_avg_val_sent_contract": ("Avg ERC20 value sent to contracts", "Average value sent to contracts in ERC20 token transactions."),
    "erc20_uniq_sent_token_name": ("Distinct tokens sent", "Number of unique ERC20 tokens sent."),
    "erc20_uniq_rec_token_name": ("Distinct tokens received", "Number of unique ERC20 tokens received."),
    "erc20_most_sent_token_type": ("Most-sent token", "Token the account sent most often. Excluded from the headline: a blank value always means suspicious."),
    "erc20_most_rec_token_type": ("Most-received token", "Token the account received most often. Excluded from the headline with the other token column."),
}

VARIANT_LABELS = {
    ("smote", "default"): "SMOTE, 0.5 threshold",
    ("class_weight", "default"): "class weights, 0.5 threshold",
    ("smote", "tuned"): "SMOTE, tuned threshold",
    ("class_weight", "tuned"): "class weights, tuned threshold",
}
MODEL_LABELS = {"xgboost": "XGBoost", "svm": "SVM", "isolation_forest": "Isolation Forest"}


def feature_info(name: str) -> dict[str, str]:
    """Return ``{"label", "description"}`` for a column; falls back to the column name."""
    label, desc = FEATURE_LABELS.get(name, (name.replace("_", " ").capitalize(), ""))
    return {"label": label, "description": desc}


def _r(x: Any, nd: int = 4) -> float | None:
    """Round a number for JSON; None/NaN/strings ('not run') become None."""
    if x is None or isinstance(x, str):
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, nd)


def _sig(x: Any, sig: int = 4) -> float | None:
    """Round to ``sig`` significant figures (feature values span many magnitudes)."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    return float(f"{x:.{sig}g}")


# ---------------------------------------------------------------------------
# Per-account records
# ---------------------------------------------------------------------------

def xgb_contributions(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """XGBoost native per-feature contributions (log-odds) and margins.

    Returns:
        (contribs, margin): contribs has shape (n, n_features + 1), the last
        column being the base value; margin has shape (n,).
    """
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    dm = xgb.DMatrix(X, feature_names=[str(c) for c in X.columns])
    contribs = booster.predict(dm, pred_contribs=True)
    margin = booster.predict(dm, output_margin=True)
    return np.asarray(contribs, dtype=float), np.asarray(margin, dtype=float)


def outcome_of(truth: int, verdict: int) -> str:
    """'correct', 'false_alarm' (benign flagged) or 'missed' (suspicious not flagged)."""
    if truth == verdict:
        return "correct"
    return "false_alarm" if verdict == 1 else "missed"


def build_account_records(
    model: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    scores: Any,
    pred: Any,
    raw_X: pd.DataFrame | None = None,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """One anonymous record per test account.

    Args:
        model: Fitted XGBClassifier (or Booster).
        X_test: Model input (scaled) features, in test-set order.
        y_test: True labels (1 = suspicious).
        scores: Predicted probability of suspicious.
        pred: Model verdicts (1 = suspicious) at its threshold.
        raw_X: Unscaled feature values aligned with ``X_test`` (same index and
            columns), used for the displayed values. Defaults to ``X_test``.
        top_k: Number of contributions kept per account.

    Returns:
        List of dicts with id, score, verdict, truth, outcome, base, margin,
        top (feature, value, contribution) and rest (sum of the other
        contributions), so that ``base + sum(top) + rest == margin``.
    """
    contribs, margin = xgb_contributions(model, X_test)
    feats = list(X_test.columns)
    raw = (raw_X if raw_X is not None else X_test).loc[X_test.index, feats].to_numpy(dtype=float)
    y = np.asarray(y_test, dtype=int)
    s = np.asarray(scores, dtype=float)
    p = np.asarray(pred, dtype=int)
    width = max(4, len(str(len(X_test))))
    records = []
    for i in range(len(X_test)):
        c = contribs[i, :-1]
        order = np.argsort(-np.abs(c), kind="stable")[:top_k]
        top = [
            {"f": feats[j], "v": _sig(raw[i, j]), "c": round(float(c[j]), 4)}
            for j in order
        ]
        base = float(contribs[i, -1])
        rest = float(margin[i] - base - sum(t["c"] for t in top))
        records.append({
            "id": f"Test account #{i + 1:0{width}d}",
            "score": round(float(s[i]), 4),
            "verdict": "suspicious" if p[i] == 1 else "benign",
            "truth": "suspicious" if y[i] == 1 else "benign",
            "outcome": outcome_of(int(y[i]), int(p[i])),
            "base": round(base, 4),
            "margin": round(float(margin[i]), 4),
            "top": top,
            "rest": round(rest, 4),
            "n_rest": len(feats) - len(top),
        })
    return records


def global_importance(model: Any, X: pd.DataFrame) -> list[dict[str, Any]]:
    """Mean absolute contribution per feature over ``X``, largest first."""
    contribs, _ = xgb_contributions(model, X)
    mean_abs = np.abs(contribs[:, :-1]).mean(axis=0)
    order = np.argsort(-mean_abs, kind="stable")
    return [{"f": str(X.columns[j]), "mean_abs": round(float(mean_abs[j]), 4)} for j in order]


def find_addresses(text: str) -> list[str]:
    """Address-like strings (0x + 40 hex characters) in ``text``."""
    return ADDRESS_RE.findall(text)


# ---------------------------------------------------------------------------
# Headline numbers from results/
# ---------------------------------------------------------------------------

def _require(res_dir: str | Path, prefix: str) -> dict[str, Any]:
    d = latest_result(res_dir, prefix)
    if d is None:
        raise FileNotFoundError(f"No results/{prefix}_*.json")
    return d


def _variant_label(v: dict[str, Any]) -> str:
    thr = "default" if v["threshold"] == "default" else "tuned"
    return VARIANT_LABELS.get((v["imbalance"], thr), f"{v['imbalance']}, {thr} threshold")


def _verdict(v: dict[str, Any], is_baseline: bool) -> str:
    """Plain-English verdict for a Phase 2.3 selected variant vs its baseline."""
    if is_baseline:
        return "baseline kept"
    if v["test"]["tn"] == 0:
        return "flags every account: not a gain"
    lo, hi = v["bootstrap"].get("diff_lo"), v["bootstrap"].get("diff_hi")
    if lo is not None and lo > 0:
        return "real gain"
    if hi is not None and hi < 0:
        return "real loss"
    return "no measurable change"


def build_summary(res_dir: str | Path = "results/") -> dict[str, Any]:
    """Collect the site's headline numbers from the latest committed results."""
    ladder = _require(res_dir, "phase2_0d_ladder_benchmark")
    acc = _require(res_dir, "phase2_3_accuracy")
    abl = _require(res_dir, "phase2_4_ablation")
    speed = _require(res_dir, "phase2_2_speed_check")
    bench = _require(res_dir, "phase1_8_benchmark")
    token = latest_result(res_dir, "phase1_9_token_proxy")

    sources = [d["_source_file"] for d in (ladder, acc, abl, speed, bench) + ((token,) if token else ())]

    diag = ladder["diagnostics"]
    a_diag, b_diag = diag["pipeline_a"], diag["rung_b"]

    comparison = []
    for row in ladder["master_table"]:
        if row["model"] not in ("XGBoost", "SVM", "Isolation Forest"):
            continue
        comparison.append({
            "model": row["model"],
            "stage": "GA-tuned" if row["stage"] == "GA Tuned" else "default",
            "paper_accuracy": _r(row["paper_accuracy"]),
            "a_accuracy": _r(row["pipeline_a_accuracy"]),
            "b_accuracy": _r(row["rung_b_accuracy"]),
            "paper_f1": _r(row["paper_f1"]),
            "a_f1": _r(row["pipeline_a_f1"]),
            "b_f1": _r(row["rung_b_f1"]),
            "b_roc_auc": _r(row["rung_b_roc_auc"]),
            "b_pr_auc": _r(row["rung_b_pr_auc"]),
        })

    table2 = []
    for row in bench["rows"]:
        if row["model"] in ("XGBoost", "SVM", "Isolation Forest"):
            table2.append({
                "model": row["model"], "stage": row["stage"],
                "paper_accuracy": _r(row.get("paper_accuracy")),
                "a_pso_accuracy": _r(row.get("pipeline_a_pso_accuracy")),
                "a_table2_accuracy": _r(row.get("pipeline_a_table2_accuracy")),
            })

    token_cmp = []
    variants = []
    for key, m in acc["models"].items():
        v0 = m["variants"]["V0"]
        token_cmp.append({
            "model": MODEL_LABELS.get(key, key),
            "with_token_f1": _r(acc["with_token_v0"][key]["f1"]),
            "without_token_f1": _r(v0["test"]["f1"]),
        })
        sel = m["selected"]
        sv = m["variants"][sel]
        variants.append({
            "model": MODEL_LABELS.get(key, key),
            "baseline_f1": _r(v0["test"]["f1"]),
            "baseline_ci": [_r(v0["bootstrap"]["f1_lo"]), _r(v0["bootstrap"]["f1_hi"])],
            "selected": sel,
            "selected_label": _variant_label(sv),
            "selected_f1": _r(sv["test"]["f1"]),
            "diff_ci": [_r(sv["bootstrap"].get("diff_lo")), _r(sv["bootstrap"].get("diff_hi"))],
            "verdict": _verdict(sv, sel == "V0"),
        })

    xv0 = acc["models"]["xgboost"]["variants"]["V0"]
    headline = {
        "model": "XGBoost",
        "description": "Pipeline B (leakage-safe), PSO features without the token columns, GA-tuned",
        "n_features": acc["n_features"],
        "f1": _r(xv0["test"]["f1"]),
        "f1_ci": [_r(xv0["bootstrap"]["f1_lo"]), _r(xv0["bootstrap"]["f1_hi"])],
        "precision": _r(xv0["test"]["precision"]),
        "recall": _r(xv0["test"]["recall"]),
        "pr_auc": _r(xv0["test"]["pr_auc"]),
        "confusion": {k: int(xv0["test"][k]) for k in ("tn", "fp", "fn", "tp")},
        "with_token_f1": _r(acc["with_token_v0"]["xgboost"]["f1"]),
    }

    arms = []
    for name, a in abl["arms"].items():
        arms.append({
            "arm": name, "features": a["feature_selection"], "search": a["search"],
            "n_features": a["n_features"], "cv_f1": _r(a["cv_f1"]),
            "test_f1": _r(a["test"]["f1"]),
            "f1_ci": [_r(a["bootstrap"]["f1_lo"]), _r(a["bootstrap"]["f1_hi"])],
            "diff_ci": [_r(a["bootstrap"].get("diff_lo")), _r(a["bootstrap"].get("diff_hi"))],
        })

    runs = []
    for r in speed["runs"]:
        runs.append({
            "pipeline": r["pipeline"].upper(), "model": MODEL_LABELS.get(r["model"], r["model"]),
            "before_min": _r(r["reference"]["ga_seconds"] / 60, 2),
            "after_min": _r(r["ga_seconds"] / 60, 2),
            "speedup": _r(r["speedup"], 2),
            "identical": bool(r["comparison"]["identical"]),
        })
    before = sum(r["reference"]["ga_seconds"] for r in speed["runs"]) / 60
    after = sum(r["ga_seconds"] for r in speed["runs"]) / 60

    token_rule = None
    if token:
        rule = token["single_column_rule"]["pipeline_b_test"]
        cross = rule["crosstab"]["blank"]
        token_rule = {
            "column": token["token_proxy_column"],
            "rule_f1": _r(rule["metrics"]["f1"]),
            "rule_accuracy": _r(rule["metrics"]["accuracy"]),
            "blank_suspicious_test": int(cross.get("1", 0)),
            "blank_benign_test": int(cross.get("0", 0)),
            "blank_suspicious_all": int(token["single_column_rule"]["pipeline_a_cleaned"]["crosstab"]["blank"].get("1", 0)),
            "blank_benign_all": int(token["single_column_rule"]["pipeline_a_cleaned"]["crosstab"]["blank"].get("0", 0)),
        }

    dup = ladder.get("duplicate_diagnostics", {})
    duplicates = None
    if dup:
        duplicates = {
            "rows": int(dup["duplicate_rows"]["total_rows"]),
            "redundant": int(dup["duplicate_rows"]["redundant_rows_count"]),
            "redundant_ratio": _r(dup["duplicate_rows"]["redundant_ratio"]),
            "test_in_train": int(dup["train_test_overlap"]["test_rows_in_train_count"]),
        }

    return {
        "sources": sources,
        "duplicates": duplicates,
        "test_set": {
            "n": int(b_diag["test_size"]),
            "benign": int(b_diag["test_class_counts"]["0"]),
            "suspicious": int(b_diag["test_class_counts"]["1"]),
            "majority_accuracy": _r(b_diag["majority_class_accuracy"]),
        },
        "pipeline_a_test": {
            "n": int(a_diag["test_size"]),
            "synthetic_fraction": _r(a_diag["synthetic_fraction"]),
            "synthetic": int(bench["diagnostics"]["synthetic_test_count"]),
        },
        "comparison": comparison,
        "pipeline_a_table2": table2,
        "headline": headline,
        "token": {"rule": token_rule, "f1": token_cmp},
        "variants": variants,
        "ablation": {"budget": abl["budget_evaluations"], "arms": arms,
                     "best_by_cv": abl["best_by_cv"], "pso_ga_wins_cv": bool(abl["pso_ga_wins_cv"])},
        "speed": {"runs": runs, "before_min": _r(before, 1), "after_min": _r(after, 1),
                  "speedup": _r(before / after, 2), "all_identical": bool(speed["all_identical"]),
                  "n_workers": speed.get("n_workers")},
    }


# ---------------------------------------------------------------------------
# Real data: final model
# ---------------------------------------------------------------------------

def raw_test_features(cfg: dict[str, Any], index: pd.Index, columns: list[str]) -> pd.DataFrame:
    """Unscaled test-set feature values, rebuilt with Pipeline B's own load/clean/split steps."""
    from src.data import load_raw, split_columns
    from src.pipeline_b import get_pipeline_b_cfg
    from src.preprocess import clean_missing, split_stratified

    cfg_b = get_pipeline_b_cfg(cfg)
    df, _ = load_raw(cfg_b)
    X_raw, y_raw, meta_raw = split_columns(df, cfg_b)
    X_clean, y_clean, _meta, _ = clean_missing(X_raw, y_raw, meta_raw, cfg_b)
    _, X_test_raw, _, _ = split_stratified(X_clean, y_clean, cfg_b)
    if not X_test_raw.index.equals(index):
        raise AssertionError("Raw test split does not match the final model's test index")
    return X_test_raw.loc[index, columns]


def final_model_block(fm: dict[str, Any]) -> dict[str, Any]:
    m = fm["test_metrics"]
    return {
        "model": "XGBoost",
        "variant": fm["variant"],
        "imbalance": "class weights" if fm["weighted"] else "SMOTE",
        "threshold": 0.5 if fm["threshold"] is None else _r(fm["threshold"]),
        "n_features": len(fm["feature_names"]),
        "metrics": {k: _r(m[k]) for k in ("f1", "precision", "recall", "pr_auc", "roc_auc", "mcc")},
        "confusion": {k: int(m[k]) for k in ("tn", "fp", "fn", "tp")},
        "source": fm["source_file"],
    }


def write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    if find_addresses(text):
        raise ValueError(f"Refusing to write {path}: address-like string found")
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    from src.final_model import load_final_model

    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    res_dir = cfg.get("paths", {}).get("results", "results/")

    fm = load_final_model(cfg, check=True)
    data = fm["data"]
    X_test = data["X_test"]
    raw = raw_test_features(cfg, X_test.index, list(X_test.columns))
    records = build_account_records(
        fm["model"], X_test, data["y_test"], fm["test_scores"], fm["test_pred"], raw_X=raw
    )

    summary = build_summary(res_dir)
    summary["final_model"] = final_model_block(fm)
    summary["final_model"]["importance"] = global_importance(fm["model"], X_test)[:10]
    summary["sources"].append(fm["source_file"] + " (final model refit)")

    features = {name: feature_info(name) for name in FEATURE_LABELS}

    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_json(SITE_DATA_DIR / "summary.json", summary)
    write_json(SITE_DATA_DIR / "accounts.json", {"threshold": summary["final_model"]["threshold"],
                                                 "features_used": list(X_test.columns),
                                                 "accounts": records})
    write_json(SITE_DATA_DIR / "features.json", features)

    counts = pd.Series([r["outcome"] for r in records]).value_counts().to_dict()
    print(f"Wrote {len(records)} accounts ({counts}) and summary to {SITE_DATA_DIR}/")


if __name__ == "__main__":
    main()
