"""The project's final model: one definition shared by SHAP (3.3), the demo site and the write-up.

Final model = XGBoost on Pipeline B without the two token columns (the
headline feature set since 2026-12-01), using the variant chosen in Phase 2.3
by inner-CV F1 on the training set (never by test results). Its
hyperparameters and threshold come from the latest
``results/phase2_3_accuracy_*.json``; this module only refits it
deterministically (fixed seed) and checks that the refit reproduces the
recorded test metrics.

Usage:
    from src.final_model import load_final_model
    fm = load_final_model(cfg)   # dict: model, data, feature_names, ...
    python -m src.final_model    # prints the check
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.accuracy import report_metrics
from src.data import normalise_column_name
from src.ga import build_tuned_model, class_weight_ratio
from src.models import fit_predict_scores
from src.pipeline_b import build_pipeline_b_data, get_pipeline_b_ga_cfg
from src.profiling import latest_result

MODEL = "xgboost"


def load_final_model(cfg: dict[str, Any], check: bool = True) -> dict[str, Any]:
    """Refit the final model and return it with its data and test predictions.

    Args:
        cfg: Configuration dictionary.
        check: If True, raise if the refit does not reproduce the Phase 2.3
            test metrics (F1, PR-AUC, MCC) exactly.

    Returns:
        dict with model, variant, params, threshold (None = default rule),
        weighted flag, data (Pipeline B no-token dict), feature_names,
        test_scores, test_pred, test_metrics and source file.
    """
    res_dir = cfg.get("paths", {}).get("results", "results/")
    acc = latest_result(res_dir, "phase2_3_accuracy")
    if acc is None:
        raise FileNotFoundError("No results/phase2_3_accuracy_*.json; run python -m src.accuracy first.")
    entry = acc["models"][MODEL]
    variant = entry["selected"]
    v = entry["variants"][variant]
    params = v["best_params"]
    weighted = v["imbalance"] == "class_weight"
    threshold = None if v["threshold"] == "default" else float(v["threshold"])

    token_cols = [normalise_column_name(c) for c in cfg.get("data", {}).get("categorical_columns", [])]
    data = build_pipeline_b_data(cfg, exclude_columns=token_cols, pso_pipeline="pipeline_b_no_token")
    cfg_ga = get_pipeline_b_ga_cfg(cfg)

    if weighted:
        X_fit, y_fit = data["X_train_natural"], data["y_train_natural"]
        model = build_tuned_model(MODEL, params, cfg_ga, class_weight_ratio(y_fit))
    else:
        X_fit, y_fit = data["X_train"], data["y_train"]
        model = build_tuned_model(MODEL, params, cfg_ga, None)
    pred, scores = fit_predict_scores(MODEL, model, X_fit, y_fit, data["X_test"])
    if threshold is not None:
        pred = (scores >= threshold).astype(int)

    y_test = np.asarray(data["y_test"], dtype=int)
    metrics = report_metrics(y_test, pred, scores)
    if check:
        for k in ("f1", "pr_auc", "mcc"):
            if not np.isclose(metrics[k], v["test"][k], rtol=0, atol=1e-12):
                raise AssertionError(
                    f"Final model refit does not reproduce Phase 2.3 {k}: {metrics[k]} vs {v['test'][k]}"
                )

    return {
        "model": model, "variant": variant, "params": params, "threshold": threshold,
        "weighted": weighted, "data": data, "feature_names": list(data["X_test"].columns),
        "test_scores": scores, "test_pred": pred, "test_metrics": metrics,
        "source_file": acc["_source_file"],
    }


def main() -> None:
    with open(Path("config/config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fm = load_final_model(cfg)
    m = fm["test_metrics"]
    print(f"Final model: XGBoost {fm['variant']} (weighted={fm['weighted']}, threshold={fm['threshold']}), "
          f"{len(fm['feature_names'])} features, from {fm['source_file']}")
    print(f"Test: F1 {m['f1']:.4f}, precision {m['precision']:.4f}, recall {m['recall']:.4f}, "
          f"PR-AUC {m['pr_auc']:.4f}, false alarms {m['fp']}, missed {m['fn']} (reproduces Phase 2.3: yes)")


if __name__ == "__main__":
    main()
