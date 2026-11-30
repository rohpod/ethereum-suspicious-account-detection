"""Phase 3.3: SHAP explanations of the final XGBoost model.

The paper (El-Attar et al., Cryptography 2025, 9, 63) offers no
explainability. It claims PSO selects "the most significant features"
(Section 5, Table 2). This module checks that claim against what the model
actually uses:

1. SHAP values (TreeExplainer, log-odds units) of the final model
   (``src.final_model``) on the natural Pipeline B test set; global ranking by
   mean |SHAP|; beeswarm and bar figures.
2. The ranking compared with the paper's Table 2, our PSO selection and
   XGBoost's built-in gain importance. As a direct test of the PSO claim, an
   untuned XGBoost on all 45 no-token candidates (Phase 2.4 arm "all features
   + defaults") is also explained: are its most used features the ones PSO kept?
3. Label-proxy check: SHAP for the with-token Pipeline B XGBoost (Phase 2.0c GA
   parameters, SMOTE'd train) shows how dominant ``erc20_most_sent_token_type`` is.
4. Per-account top-5 contributions (feature, raw value, SHAP) plus base value
   for every test account, for the demo website.

Usage:
    python -m src.explain
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import yaml
from scipy.stats import spearmanr

from src.ablation import build_b_all_features
from src.accuracy import report_metrics
from src.data import load_raw, normalise_column_name, split_columns
from src.evaluate import write_results
from src.final_model import load_final_model
from src.ga import build_tuned_model
from src.models import fit_predict_scores
from src.pipeline_b import (
    build_pipeline_b_data,
    get_pipeline_b_cfg,
    get_pipeline_b_ga_cfg,
)
from src.preprocess import clean_missing, split_stratified
from src.profiling import latest_result

matplotlib.use("Agg")

TOKEN_FEATURE = "erc20_most_sent_token_type"
TOP_K = 10
PER_ACCOUNT_K = 5
FIG_DIR = Path("results/figures")

# Short labels and plain-English meanings, from the paper's Table A2 (wording
# lightly edited). Columns without a Table A2 row say so.
FEATURE_INFO: dict[str, tuple[str, str]] = {
    "avg_min_between_sent_tnx": ("Avg min between sent tx", "Average time (minutes) between transactions the account sent."),
    "avg_min_between_received_tnx": ("Avg min between received tx", "Average time (minutes) between transactions the account received."),
    "time_diff_between_first_and_last_mins": ("Active span (mins)", "Time (minutes) between the account's first and last transaction."),
    "sent_tnx": ("Sent tx", "Number of normal transactions sent."),
    "received_tnx": ("Received tx", "Number of normal transactions received."),
    "number_of_created_contracts": ("Created contracts", "Number of contract-creation transactions."),
    "unique_received_from_addresses": ("Unique senders", "Number of distinct addresses the account received from."),
    "unique_sent_to_addresses": ("Unique recipients", "Number of distinct addresses the account sent to."),
    "min_value_received": ("Min value received", "Smallest amount of Ether ever received."),
    "max_value_received": ("Max value received", "Largest amount of Ether ever received."),
    "avg_val_received": ("Avg value received", "Average amount of Ether received."),
    "min_val_sent": ("Min value sent", "Smallest amount of Ether ever sent."),
    "max_val_sent": ("Max value sent", "Largest amount of Ether ever sent."),
    "avg_val_sent": ("Avg value sent", "Average amount of Ether sent."),
    "min_value_sent_to_contract": ("Min value to contract", "Smallest amount of Ether sent to a contract."),
    "max_val_sent_to_contract": ("Max value to contract", "Largest amount of Ether sent to a contract."),
    "avg_value_sent_to_contract": ("Avg value to contract", "Average amount of Ether sent to contracts."),
    "total_transactions_including_tnx_to_create_contract": ("Total tx", "Total number of transactions, including contract creation."),
    "total_ether_sent": ("Total Ether sent", "Total Ether sent by the account."),
    "total_ether_received": ("Total Ether received", "Total Ether received by the account."),
    "total_ether_sent_contracts": ("Total Ether to contracts", "Total Ether sent to contract addresses."),
    "total_ether_balance": ("Ether balance", "Ether balance after all transactions."),
    "total_erc20_tnxs": ("ERC20 tx", "Number of ERC20 token transfers."),
    "erc20_total_ether_received": ("ERC20 received (Ether)", "Total value of ERC20 tokens received, in Ether."),
    "erc20_total_ether_sent": ("ERC20 sent (Ether)", "Total value of ERC20 tokens sent, in Ether."),
    "erc20_total_ether_sent_contract": ("ERC20 sent to contracts (Ether)", "Total value of ERC20 tokens sent to contracts, in Ether."),
    "erc20_uniq_sent_addr": ("ERC20 unique recipients", "Number of distinct addresses the account sent ERC20 tokens to."),
    "erc20_uniq_rec_addr": ("ERC20 unique senders", "Number of distinct addresses the account received ERC20 tokens from."),
    "erc20_uniq_sent_addr_1": ("ERC20 uniq sent addr.1", "Second 'unique ERC20 sent address' column in the dataset (not described in Table A2)."),
    "erc20_uniq_rec_contract_addr": ("ERC20 unique sender contracts", "Number of distinct contracts the account received ERC20 tokens from."),
    "erc20_avg_time_between_sent_tnx": ("ERC20 avg time between sent", "Average time (minutes) between ERC20 transfers sent."),
    "erc20_avg_time_between_rec_tnx": ("ERC20 avg time between received", "Average time (minutes) between ERC20 transfers received."),
    "erc20_avg_time_between_rec_2_tnx": ("ERC20 avg time between rec 2", "Second ERC20 received-timing column (not described in Table A2)."),
    "erc20_avg_time_between_contract_tnx": ("ERC20 avg time between contract tx", "Average time (minutes) between ERC20 contract transactions."),
    "erc20_min_val_rec": ("ERC20 min received", "Smallest ERC20 value received (in Ether)."),
    "erc20_max_val_rec": ("ERC20 max received", "Largest ERC20 value received (in Ether)."),
    "erc20_avg_val_rec": ("ERC20 avg received", "Average ERC20 value received (in Ether)."),
    "erc20_min_val_sent": ("ERC20 min sent", "Smallest ERC20 value sent (in Ether)."),
    "erc20_max_val_sent": ("ERC20 max sent", "Largest ERC20 value sent (in Ether)."),
    "erc20_avg_val_sent": ("ERC20 avg sent", "Average ERC20 value sent (in Ether)."),
    "erc20_min_val_sent_contract": ("ERC20 min sent to contract", "Smallest ERC20 value sent to a contract (in Ether)."),
    "erc20_max_val_sent_contract": ("ERC20 max sent to contract", "Largest ERC20 value sent to a contract (in Ether)."),
    "erc20_avg_val_sent_contract": ("ERC20 avg sent to contract", "Average ERC20 value sent to contracts (in Ether)."),
    "erc20_uniq_sent_token_name": ("ERC20 tokens sent (unique)", "Number of distinct ERC20 tokens sent."),
    "erc20_uniq_rec_token_name": ("ERC20 tokens received (unique)", "Number of distinct ERC20 tokens received."),
    "erc20_most_sent_token_type": ("Most sent token type", "The ERC20 token the account sent most (frequency-encoded)."),
    "erc20_most_rec_token_type": ("Most received token type", "The ERC20 token the account received most (frequency-encoded)."),
}


def label(feature: str) -> str:
    return FEATURE_INFO.get(feature, (feature, ""))[0]


def meaning(feature: str) -> str:
    return FEATURE_INFO.get(feature, ("", ""))[1]


# --------------------------------------------------------------------------- helpers


def compute_shap(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, float, float]:
    """TreeSHAP values in log-odds units.

    Returns (values [n, p], base value, max additivity error), where the error is
    max |sum(values) + base - model margin| over rows.
    """
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X), dtype=float)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = np.asarray(model.predict(X, output_margin=True), dtype=float)
    err = float(np.max(np.abs(values.sum(axis=1) + base - margin))) if len(X) else 0.0
    return values, base, err


def rank_importance(values: np.ndarray, feature_names: list[str]) -> list[dict[str, Any]]:
    """Rank features by mean |SHAP| (descending; ties by name)."""
    mean_abs = np.abs(np.asarray(values, dtype=float)).mean(axis=0)
    total = float(mean_abs.sum())
    order = sorted(range(len(feature_names)), key=lambda i: (-mean_abs[i], feature_names[i]))
    return [
        {"rank": r + 1, "feature": feature_names[i], "mean_abs_shap": float(mean_abs[i]),
         "share": float(mean_abs[i] / total) if total > 0 else 0.0}
        for r, i in enumerate(order)
    ]


def top_k_overlap(ranked: list[str], reference: list[str] | set[str], k: int) -> dict[str, Any]:
    """How many of the top ``k`` ranked features are in ``reference``."""
    ref = set(reference)
    top = list(ranked[:k])
    inside = [f for f in top if f in ref]
    return {"k": len(top), "in_reference": len(inside), "features_in": inside,
            "features_out": [f for f in top if f not in ref]}


def gain_importance(model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    """XGBoost built-in importance (average gain per split; unused features = 0), ranked."""
    scores = model.get_booster().get_score(importance_type="gain")
    vals = np.array([float(scores.get(f, 0.0)) for f in feature_names])
    total = float(vals.sum())
    order = sorted(range(len(feature_names)), key=lambda i: (-vals[i], feature_names[i]))
    return [{"rank": r + 1, "feature": feature_names[i], "gain": float(vals[i]),
             "share": float(vals[i] / total) if total > 0 else 0.0} for r, i in enumerate(order)]


def rank_correlation(rank_a: list[str], rank_b: list[str]) -> float:
    """Spearman correlation of two rankings over the same features."""
    pos_b = {f: i for i, f in enumerate(rank_b)}
    a = list(range(len(rank_a)))
    b = [pos_b[f] for f in rank_a]
    return float(spearmanr(a, b).statistic)


def _round(x: Any, sig: int = 6) -> Any:
    if x is None or isinstance(x, str):
        return x
    x = float(x)
    if not np.isfinite(x) or x == 0:
        return x if np.isfinite(x) else None
    return float(f"{x:.{sig}g}")


def per_account_explanations(
    values: np.ndarray,
    feature_names: list[str],
    raw_values: pd.DataFrame,
    k: int = PER_ACCOUNT_K,
) -> list[list[dict[str, Any]]]:
    """For each row, the ``k`` largest |SHAP| contributions as feature, raw value and SHAP."""
    out = []
    raw = raw_values[feature_names].to_numpy()
    for i in range(values.shape[0]):
        idx = np.argsort(-np.abs(values[i]), kind="stable")[:k]
        out.append([{"feature": feature_names[j], "value": _round(raw[i, j]), "shap": _round(values[i, j])}
                    for j in idx])
    return out


def raw_test_frame(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unscaled Pipeline B test features and identifiers (same clean + split as the models)."""
    cfg_b = get_pipeline_b_cfg(cfg)
    df, _ = load_raw(cfg_b)
    X_raw, y_raw, meta = split_columns(df, cfg_b)
    X_clean, y_clean, meta_clean, _ = clean_missing(X_raw, y_raw, meta, cfg_b)
    _, X_te, _, _ = split_stratified(X_clean, y_clean, cfg_b)
    return X_te, meta_clean.loc[X_te.index]


def token_category(v: Any) -> str:
    """Category of a raw token-type cell, as the frequency encoder sees it."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    s = str(v).strip()
    if s == "":
        return "blank"
    if s == "0":
        return "0"
    return "named token"


def value_marker(mask: pd.Series | np.ndarray, y: np.ndarray, rule: str) -> dict[str, Any]:
    """Count, suspicious rate and share of all suspicious accounts for a boolean rule."""
    m = np.asarray(mask, dtype=bool)
    y = np.asarray(y, dtype=int)
    n = int(m.sum())
    return {"rule": rule, "n": n, "suspicious_rate": float(y[m].mean()) if n else None,
            "share_of_suspicious": float(y[m].sum() / y.sum()) if y.sum() else None}


# --------------------------------------------------------------------------- figures


BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"


def _style(ax: Any) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.xaxis.grid(True, color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)


def bar_figure(
    ranking: list[dict[str, Any]], highlight: set[str], path: Path, title: str,
    in_label: str, out_label: str, n: int = 15,
) -> None:
    """Horizontal bars of mean |SHAP|; colour marks membership of ``highlight``."""
    rows = ranking[:n][::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6), dpi=150)
    colors = [BLUE if r["feature"] in highlight else ORANGE for r in rows]
    hatches = ["" if r["feature"] in highlight else "//" for r in rows]
    bars = ax.barh([label(r["feature"]) for r in rows], [r["mean_abs_shap"] for r in rows],
                   color=colors, edgecolor="white", linewidth=1.5, height=0.7)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    xmax = max(r["mean_abs_shap"] for r in rows)
    for b, r in zip(bars, rows):
        ax.text(b.get_width() + xmax * 0.01, b.get_y() + b.get_height() / 2,
                f"{r['mean_abs_shap']:.2f} ({100 * r['share']:.0f}%)", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, xmax * 1.22)
    ax.set_xlabel("Mean |SHAP value| (log-odds; share of total in brackets)", color=INK)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(facecolor=BLUE, label=in_label), Patch(facecolor=ORANGE, hatch="//", edgecolor="white", label=out_label)],
              loc="lower right", frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def beeswarm_figure(values: np.ndarray, base: float, X: pd.DataFrame, path: Path, title: str) -> None:
    exp = shap.Explanation(values=values, base_values=np.full(len(X), base), data=X.to_numpy(),
                           feature_names=[label(f) for f in X.columns])
    plt.figure()
    shap.plots.beeswarm(exp, max_display=15, show=False, plot_size=(10, 7))
    fig = plt.gcf()
    fig.axes[0].set_title(title, fontsize=11, loc="left")
    fig.axes[0].set_xlabel("SHAP value (log-odds; > 0 pushes towards suspicious)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main run


def explain_with_token(cfg: dict[str, Any]) -> dict[str, Any]:
    """SHAP for the with-token Pipeline B XGBoost (label-proxy check)."""
    res_dir = cfg.get("paths", {}).get("results", "results/")
    ga = latest_result(res_dir, "phase2_0c_ga_b_xgboost")
    if ga is None:
        raise FileNotFoundError("No results/phase2_0c_ga_b_xgboost_*.json")
    data = build_pipeline_b_data(cfg)
    if list(data["X_test"].columns) != ga["feature_names"]:
        raise AssertionError("With-token PSO features differ from the committed GA run.")
    model = build_tuned_model("xgboost", ga["best_params"], get_pipeline_b_ga_cfg(cfg), None)
    pred, scores = fit_predict_scores("xgboost", model, data["X_train"], data["y_train"], data["X_test"])
    y_test = np.asarray(data["y_test"], dtype=int)
    metrics = report_metrics(y_test, pred, scores)
    reproduces = bool(np.isclose(metrics["f1"], ga["test_metrics"]["f1"], rtol=0, atol=1e-12))
    return {"model": model, "data": data, "metrics": metrics, "source": ga["_source_file"],
            "reproduces_f1": reproduces, "recorded_f1": ga["test_metrics"]["f1"]}


def explain_all_features(cfg: dict[str, Any]) -> dict[str, Any]:
    """Untuned XGBoost on all 45 no-token candidates (Phase 2.4 arm 'all features + defaults')."""
    token_cols = [normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])]
    data = build_b_all_features(cfg, token_cols)
    model = build_tuned_model("xgboost", {}, get_pipeline_b_ga_cfg(cfg), None)
    pred, scores = fit_predict_scores("xgboost", model, data["X_train"], data["y_train"], data["X_test"])
    metrics = report_metrics(np.asarray(data["y_test"], dtype=int), pred, scores)
    abl = latest_result(cfg.get("paths", {}).get("results", "results/"), "phase2_4_ablation")
    recorded = abl["arms"]["all features + defaults"]["test"]["f1"] if abl else None
    reproduces = recorded is not None and bool(np.isclose(metrics["f1"], recorded, rtol=0, atol=1e-12))
    return {"model": model, "data": data, "metrics": metrics, "reproduces_f1": reproduces, "recorded_f1": recorded}


def run_explain(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table2 = list(cfg.get("features", {}).get("table2_reference", []))
    table2_ambiguous = sorted({c for cands in cfg.get("pso", {}).get("table2_ambiguous", {}).values() for c in cands})

    # 1. Final model
    t = time.perf_counter()
    fm = load_final_model(cfg, check=True)
    model, X_test = fm["model"], fm["data"]["X_test"]
    features = fm["feature_names"]
    values, base, add_err = compute_shap(model, X_test)
    contribs = model.get_booster().predict(xgb.DMatrix(X_test), pred_contribs=True)
    native_err = float(np.max(np.abs(contribs[:, :-1] - values)))
    ranking = rank_importance(values, features)
    ranked = [r["feature"] for r in ranking]
    gain = gain_importance(model, features)
    gain_ranked = [r["feature"] for r in gain]
    timings["final_model_shap"] = time.perf_counter() - t

    # 2. Comparisons
    pso_no_token = features  # final model's features are exactly PSO's selection
    n_used = sum(1 for r in ranking if r["mean_abs_shap"] > 0)
    small = [r["feature"] for r in ranking if r["share"] < 0.01]
    cum = np.cumsum([r["share"] for r in ranking])
    comparison = {
        "top10_in_table2": top_k_overlap(ranked, table2, TOP_K),
        "top10_in_table2_incl_ambiguous": top_k_overlap(ranked, set(table2) | set(table2_ambiguous), TOP_K),
        "table2_in_model": {"available": [f for f in table2 if f in features],
                            "not_selected_by_pso": [f for f in table2 if f not in features]},
        "table2_ranks_in_model": {f: ranked.index(f) + 1 for f in table2 if f in features},
        "pso_selected": len(pso_no_token),
        "pso_features_used": n_used,
        "pso_features_below_1pct_share": small,
        "features_for_80pct_of_total": int(np.searchsorted(cum, 0.8) + 1),
        "top10_shap_vs_gain_overlap": top_k_overlap(ranked, gain_ranked[:TOP_K], TOP_K),
        "spearman_shap_vs_gain": rank_correlation(ranked, gain_ranked),
    }

    # 2b. All-features model: does PSO keep what an unrestricted model uses?
    t = time.perf_counter()
    af = explain_all_features(cfg)
    af_feats = list(af["data"]["X_test"].columns)
    af_values, _af_base, af_err = compute_shap(af["model"], af["data"]["X_test"])
    af_rank = rank_importance(af_values, af_feats)
    af_ranked = [r["feature"] for r in af_rank]
    all_features = {
        "n_features": len(af_feats), "test_f1": af["metrics"]["f1"], "recorded_f1": af["recorded_f1"],
        "reproduces_phase2_4": af["reproduces_f1"], "additivity_max_error": af_err,
        "ranking": af_rank,
        "top10_in_pso": top_k_overlap(af_ranked, pso_no_token, TOP_K),
        "top10_in_table2": top_k_overlap(af_ranked, table2, TOP_K),
        "top26_in_pso": top_k_overlap(af_ranked, pso_no_token, len(pso_no_token)),
        "share_of_total_on_pso_features": float(sum(r["share"] for r in af_rank if r["feature"] in set(pso_no_token))),
        "pso_dropped_ranks": {f: af_ranked.index(f) + 1 for f in af_ranked if f not in set(pso_no_token)},
    }
    timings["all_features_shap"] = time.perf_counter() - t

    # 3. With-token label-proxy check
    t = time.perf_counter()
    wt = explain_with_token(cfg)
    wt_X = wt["data"]["X_test"]
    wt_feats = list(wt_X.columns)
    wt_values, wt_base, wt_err = compute_shap(wt["model"], wt_X)
    wt_rank = rank_importance(wt_values, wt_feats)
    tok_i = wt_feats.index(TOKEN_FEATURE)
    top_feature_per_row = np.argmax(np.abs(wt_values), axis=1)
    X_raw_test, _ = raw_test_frame(cfg)
    if not X_raw_test.index.equals(wt_X.index) or not X_raw_test.index.equals(X_test.index):
        raise AssertionError("Raw test rows do not line up with the model test rows.")
    cats = X_raw_test[TOKEN_FEATURE].map(token_category)
    y_wt = np.asarray(wt["data"]["y_test"], dtype=int)
    by_cat = {}
    for c in sorted(cats.unique()):
        m = (cats == c).to_numpy()
        by_cat[c] = {"n": int(m.sum()), "suspicious_rate": float(y_wt[m].mean()),
                     "mean_token_shap": float(wt_values[m, tok_i].mean()),
                     "token_is_top_feature_rate": float((top_feature_per_row[m] == tok_i).mean())}
    second = next(r for r in wt_rank if r["feature"] != TOKEN_FEATURE)
    tok_row = next(r for r in wt_rank if r["feature"] == TOKEN_FEATURE)
    with_token = {
        "source_ga": wt["source"], "test_f1": wt["metrics"]["f1"], "recorded_f1": wt["recorded_f1"],
        "reproduces_phase2_0c": wt["reproduces_f1"], "additivity_max_error": wt_err, "base_value": wt_base,
        "ranking": wt_rank,
        "token_rank": tok_row["rank"], "token_share": tok_row["share"],
        "token_mean_abs_shap": tok_row["mean_abs_shap"],
        "ratio_to_next_feature": tok_row["mean_abs_shap"] / second["mean_abs_shap"] if second["mean_abs_shap"] else None,
        "next_feature": second["feature"],
        "token_is_top_feature_rate": float((top_feature_per_row == tok_i).mean()),
        "token_is_top_feature_rate_suspicious": float((top_feature_per_row[y_wt == 1] == tok_i).mean()),
        "by_token_category": by_cat,
    }
    timings["with_token_shap"] = time.perf_counter() - t

    # 3b. Simple value markers behind the top no-token features (test set, raw values)
    y_te = np.asarray(fm["data"]["y_test"], dtype=int)
    markers = {
        "no_erc20_activity": value_marker(X_raw_test["total_erc20_tnxs"] == 0, y_te,
                                          "total_erc20_tnxs == 0 (no ERC20 transfers)"),
        "no_erc20_senders": value_marker(X_raw_test["erc20_uniq_rec_addr"] == 0, y_te,
                                         "erc20_uniq_rec_addr == 0"),
        "erc20_min_received_1_337": value_marker((X_raw_test["erc20_min_val_rec"] - 1.337).abs() < 1e-9, y_te,
                                                 "erc20_min_val_rec == 1.337 exactly"),
    }

    # 4. Per-account explanations (final model)
    tops = per_account_explanations(values, features, X_raw_test)
    y_test = np.asarray(fm["data"]["y_test"], dtype=int)
    # Real Ethereum addresses are deliberately NOT written: publishing addresses
    # next to "suspicious" labels could harm real people (see docs/SHAP.md).
    accounts = []
    for i, row_id in enumerate(X_test.index):
        accounts.append({
            "row": int(row_id),
            "y_true": int(y_test[i]), "pred": int(fm["test_pred"][i]),
            "score": _round(fm["test_scores"][i]),
            "margin": _round(base + values[i].sum()),
            "top": tops[i],
        })

    # Figures
    t = time.perf_counter()
    figs = {
        "beeswarm_final": FIG_DIR / "phase3_3_shap_beeswarm_final.png",
        "bar_final": FIG_DIR / "phase3_3_shap_bar_final.png",
        "bar_all_features": FIG_DIR / "phase3_3_shap_bar_all_features.png",
        "bar_with_token": FIG_DIR / "phase3_3_shap_bar_with_token.png",
    }
    beeswarm_figure(values, base, X_test, figs["beeswarm_final"],
                    "Final XGBoost (no token columns): SHAP values per test account")
    bar_figure(ranking, set(table2), figs["bar_final"],
               "Final XGBoost: global feature importance (mean |SHAP|, test set)",
               "In paper's Table 2", "Not in Table 2")
    bar_figure(af_rank, set(pso_no_token), figs["bar_all_features"],
               "Untuned XGBoost on all 45 features: mean |SHAP|, test set",
               "Selected by our PSO", "Dropped by our PSO")
    bar_figure(wt_rank, set(wt_feats) - {TOKEN_FEATURE}, figs["bar_with_token"],
               "With-token XGBoost: the token column dominates (mean |SHAP|)",
               "Other features", "Most sent token type (label proxy)")
    timings["figures"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0

    return {
        "final_model": {
            "variant": fm["variant"], "weighted": fm["weighted"], "threshold": fm["threshold"],
            "params": fm["params"], "source_file": fm["source_file"], "n_features": len(features),
            "test_metrics": fm["test_metrics"],
        },
        "shap": {
            "explainer": "shap.TreeExplainer (path-dependent), output = log-odds margin",
            "shap_version": shap.__version__, "base_value": base,
            "additivity_max_error": add_err, "max_diff_vs_xgboost_pred_contribs": native_err,
            "n_test": len(X_test),
        },
        "ranking": [{**r, "label": label(r["feature"]), "meaning": meaning(r["feature"]),
                     "in_table2": r["feature"] in table2} for r in ranking],
        "gain_ranking": gain,
        "table2_reference": table2,
        "comparison": comparison,
        "all_features_model": all_features,
        "with_token_model": with_token,
        "per_account": {
            "base_value": _round(base), "units": "log-odds (margin); probability = 1 / (1 + exp(-margin))",
            "k": PER_ACCOUNT_K, "value_units": "raw (unscaled) feature value from the dataset",
            "feature_info": {f: {"label": label(f), "meaning": meaning(f)} for f in features},
            "accounts": accounts,
        },
        "value_markers": markers,
        "figures": {k: str(v) for k, v in figs.items()},
        "timings": timings,
    }


def format_markdown(p: dict[str, Any]) -> str:
    c, af, wt, s = p["comparison"], p["all_features_model"], p["with_token_model"], p["shap"]
    t2 = set(p["table2_reference"])
    lines = [
        "# Phase 3.3: SHAP explanations of the final XGBoost",
        "",
        (f"Final model: XGBoost {p['final_model']['variant']} (class weights={p['final_model']['weighted']}), "
        f"{p['final_model']['n_features']} PSO features, no token columns; test F1 "
        f"{p['final_model']['test_metrics']['f1']:.4f} on {s['n_test']} test accounts."),
        (f"SHAP checks: base value {s['base_value']:.4f} (log-odds); max |sum(SHAP) + base - margin| = "
        f"{s['additivity_max_error']:.2e}; max difference from XGBoost's own pred_contribs = "
        f"{s['max_diff_vs_xgboost_pred_contribs']:.2e}."),
        "",
        "## Global ranking (mean |SHAP|, test set)",
        "",
        "| Rank | Feature | Mean abs SHAP | Share | In Table 2 | Gain rank | Meaning (Table A2) |",
        "|---:|---|---:|---:|:---:|---:|---|",
    ]
    gain_rank = {g["feature"]: g["rank"] for g in p["gain_ranking"]}
    for r in p["ranking"]:
        lines.append(f"| {r['rank']} | `{r['feature']}` | {r['mean_abs_shap']:.3f} | {100 * r['share']:.1f}% | "
                     f"{'yes' if r['in_table2'] else ''} | {gain_rank[r['feature']]} | {r['meaning']} |")
    o = c["top10_in_table2"]
    lines += [
        "",
        "## Comparisons",
        "",
        f"- **Top 10 vs paper's Table 2:** {o['in_reference']} of 10 are in Table 2 ({', '.join(o['features_in']) or 'none'}).",
        f"  Counting the ambiguous `erc20_uniq_sent_addr_1` as Table 2 too: {c['top10_in_table2_incl_ambiguous']['in_reference']} of 10.",
        (f"- **Table 2 features our PSO did not select** (so the final model cannot use them): "
        f"{', '.join(c['table2_in_model']['not_selected_by_pso']) or 'none'}."),
        "- **Ranks of the Table 2 features the model has:** "
        + ", ".join(f"{f} #{k}" for f, k in sorted(c["table2_ranks_in_model"].items(), key=lambda x: x[1])) + ".",
        (f"- **PSO selection:** all {c['pso_selected']} features are PSO's; {c['features_for_80pct_of_total']} of them carry 80% "
        f"of total mean |SHAP|; {len(c['pso_features_below_1pct_share'])} carry under 1% each."),
        (f"- **SHAP vs XGBoost gain:** {c['top10_shap_vs_gain_overlap']['in_reference']} of the top 10 agree; "
        f"Spearman rank correlation {c['spearman_shap_vs_gain']:.2f}."),
        "",
        "## Does PSO keep what an unrestricted model uses?",
        "",
        (f"Untuned XGBoost on all {af['n_features']} no-token features (Phase 2.4 arm, test F1 {af['test_f1']:.4f}, "
        f"reproduces Phase 2.4: {'yes' if af['reproduces_phase2_4'] else 'no'})."),
        "",
        (f"- Top 10 by SHAP that PSO selected: {af['top10_in_pso']['in_reference']} of 10. "
        f"Dropped by PSO: {', '.join(af['top10_in_pso']['features_out']) or 'none'}."),
        f"- Top 10 in Table 2: {af['top10_in_table2']['in_reference']} of 10.",
        f"- Top 26 that PSO selected: {af['top26_in_pso']['in_reference']} of 26.",
        f"- Share of total mean |SHAP| on PSO's 26 features: {100 * af['share_of_total_on_pso_features']:.1f}%.",
        "",
        "| Rank | Feature | Share | PSO selected | In Table 2 |",
        "|---:|---|---:|:---:|:---:|",
    ]
    pso = {p["ranking"][i]["feature"] for i in range(len(p["ranking"]))}
    for r in af["ranking"][:15]:
        lines.append(f"| {r['rank']} | `{r['feature']}` | {100 * r['share']:.1f}% | "
                     f"{'yes' if r['feature'] in pso else ''} | {'yes' if r['feature'] in t2 else ''} |")
    lines += [
        "",
        "## Label-proxy check: the with-token model",
        "",
        (f"With-token Pipeline B XGBoost (GA params from `{wt['source_ga']}`; test F1 {wt['test_f1']:.4f}, "
        f"reproduces Phase 2.0c: {'yes' if wt['reproduces_phase2_0c'] else 'no'})."),
        "",
        (f"- `{TOKEN_FEATURE}` ranks #{wt['token_rank']} with {100 * wt['token_share']:.1f}% of total mean |SHAP|, "
        f"{wt['ratio_to_next_feature']:.1f}x the next feature (`{wt['next_feature']}`)."),
        (f"- It is the single largest contribution for {100 * wt['token_is_top_feature_rate']:.1f}% of test accounts "
        f"({100 * wt['token_is_top_feature_rate_suspicious']:.1f}% of truly suspicious ones)."),
        "",
        "| Raw token value | Test accounts | Suspicious rate | Mean token SHAP | Token is top feature |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat, d in wt["by_token_category"].items():
        lines.append(f"| {cat} | {d['n']} | {100 * d['suspicious_rate']:.1f}% | {d['mean_token_shap']:+.2f} | "
                     f"{100 * d['token_is_top_feature_rate']:.1f}% |")
    lines += ["", "## Simple value markers (test set)", "",
              "| Rule | Accounts | Suspicious rate | Share of all suspicious |", "|---|---:|---:|---:|"]
    for d in p["value_markers"].values():
        lines.append(f"| `{d['rule']}` | {d['n']} | {100 * d['suspicious_rate']:.1f}% | "
                     f"{100 * d['share_of_suspicious']:.1f}% |")
    lines += ["", "## Figures", ""] + [f"- `{v}`" for v in p["figures"].values()]
    lines += ["", (f"Per-account top-{p['per_account']['k']} explanations for {len(p['per_account']['accounts'])} "
              "test accounts are in the JSON under `per_account`."), ""]
    return "\n".join(lines)


def main() -> None:
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    payload = run_explain(cfg)
    out = write_results("phase3_3", "shap", payload, cfg, payload.pop("timings"))
    out.with_suffix(".md").write_text(format_markdown(payload), encoding="utf-8")
    print(format_markdown(payload))
    print(f"Results written to: {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
