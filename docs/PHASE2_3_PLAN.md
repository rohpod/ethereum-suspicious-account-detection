# Phase 2.3: accuracy on Pipeline B

Status: **done (2026-12-01; results `results/phase2_3_accuracy_20261130_224910.md`, findings in `docs/FINDINGS.md`).** Only real gain: SVM with a tuned threshold (+0.038 F1). XGBoost: no variant distinguishable from baseline.

Previously: **in progress (lean scope, 2026-12-01).** Written 2026-12-01 on branch `phase2.3-accuracy`, from `main` after PR #15.

**Lean scope (decided 2026-12-01, deadline about 2026-12-04):**
- **Headline feature set:** Pipeline B **without** the two token columns (26 PSO features, `pso_pipeline_b_no_token.json`). The variants below run on that set only. With-token results appear only as the existing V0 baseline, as one caveat line.
- **2.5 folded in:** this phase's output table, together with Phase 2.2's timings, is the before/after optimisation table.
- No LightGBM.
- New GA runs: about 15 min (no-token V0 for 3 models plus V1 for XGBoost and SVM).

Reference: El-Attar et al., Cryptography 2025, 9, 63 (`docs/paper.pdf`). PLAN.md Phase 2: "2.3 Accuracy. Class weights instead of SMOTE, threshold tuning on validation folds, optional LightGBM."

## Purpose

Try to detect suspicious accounts better than the Pipeline B baseline, without touching the test set until the end.

**Against the paper.** This phase departs from the paper on purpose. The paper balances classes with SMOTE (Section 4.2.4) and uses each model's default decision rule (a 0.5 probability for XGBoost, the sign of the decision function for SVM); it never tunes a threshold. Everything here is labelled "optimised". It never replaces the paper replication (Pipeline A) or the leakage-safe baseline (Pipeline B), which stay as they are. Phase 2.5 reports the before/after.

## Where we start (Pipeline B, GA-tuned, natural test set: 1,533 benign, 270 suspicious)

| Model | Precision | Recall | F1 | PR-AUC | MCC | Errors |
|---|---:|---:|---:|---:|---:|---|
| XGBoost | 0.9815 | 0.9852 | 0.9834 | 0.9992 | 0.9804 | 5 false alarms, 4 missed |
| SVM | 0.8721 | 0.9852 | 0.9252 | 0.9931 | 0.9135 | 39 false alarms, 4 missed |
| Isolation Forest | 0.0611 | 0.2481 | 0.0980 | 0.0919 | -0.3098 | 1,030 false alarms, 203 missed |

**Two things limit what this phase can show:**
1. **With the token column, XGBoost is near the ceiling.** 9 errors in 1,803. One test account moves F1 by about 0.002, so most changes will be within noise. SVM has room: 39 false alarms.
2. **Without the token columns there is room for all models** (default XGBoost F1 0.948, SVM 0.398). As decided on 2026-12-01, every comparison is reported for **both** feature sets. That needs the no-token GA baselines, which do not exist yet; Phase 2.2 made them cheap (about 15 min).

## The variants

Each runs on Pipeline B with the same split, scaler, PSO features and stratified 5-fold GA as the baseline.

| # | How the class imbalance is handled | Decision threshold | Applies to |
|---|---|---|---|
| V0 | SMOTE in each training fold (**baseline**, as now) | model default | XGBoost, SVM, Isolation Forest |
| V1 | **Class weights instead of SMOTE**: XGBoost `scale_pos_weight` = benign / suspicious in the training fold; SVM `class_weight="balanced"` | model default | XGBoost, SVM |
| V2 | SMOTE, as V0 | **tuned on validation folds** | XGBoost, SVM, Isolation Forest |
| V3 | Class weights, as V1 | **tuned on validation folds** | XGBoost, SVM |

- **Class weights (V1, V3).** GA reruns with weights in place of fold SMOTE, so the hyperparameters can adapt. Isolation Forest ignores labels when it fits, so weights do not apply to it.
- **Threshold tuning (V2, V3).** With the variant's best hyperparameters, collect out-of-fold scores on the training set from the same 5 folds, pick the threshold that maximises suspicious-class F1, refit on the whole training set, and apply that threshold to the test set once. XGBoost uses its probability, SVM its decision value, Isolation Forest its anomaly score. For Isolation Forest the score orientation is **not** flipped, even though its ranking is inverted (ROC-AUC below 0.5); that question belongs to Phase 3.5. Threshold tuning cannot change ROC-AUC or PR-AUC, only the precision/recall trade-off.
- **Feature sets.** All variants run with the token column (the current B features) and without both token columns (`pso_pipeline_b_no_token.json`, 26 features).

## Choosing a winner without peeking at the test set

- **Rule, fixed now:** for each model and feature set, the "optimised" variant is the one with the highest **inner-CV suspicious-class F1** on the training set. Ties within 0.002 go to the simpler variant (V0 < V1 < V2 < V3).
- The test set is then scored for **every** variant and all results are reported, but the choice never uses them.
- **Uncertainty:** each variant's test F1 gets a 95% bootstrap interval, and the difference from V0 a paired bootstrap interval (2,000 resamples of the 1,803 test accounts, seed 42). A gain whose interval includes 0 is reported as "not distinguishable from the baseline". Raw counts (false alarms, missed) are shown next to every score.

## LightGBM

**Not included, unless you want it.** It is not in the paper; it would need a new dependency (`lightgbm`, not installed) and a GA search space we would have to invent. Its likely benefit is speed, not accuracy, on 7,209 rows where XGBoost already makes 9 errors. Better tested in 2.4 (ablation), alongside random search and Optuna. Say so if you want it here.

## Code

- `src/ga.py`: GA setting `ga.imbalance: smote | class_weight` (default `smote`; Pipeline A unaffected). Unlike the speed settings, this **does** change results, so it stays in the cache hash. Variant runs use separate cache namespaces (for example `pipeline_b_cw`, `pipeline_b_no_token`) so no committed cache is overwritten.
- `src/models.py`: optional class weighting for XGBoost and SVM.
- `src/accuracy.py` (new, `python -m src.accuracy`): runs the variants, threshold tuning, selection rule and bootstrap; writes `results/phase2_3_accuracy_<ts>.{json,md}`.
- Tests:
  - V0 through the new code reproduces the committed B GA results exactly;
  - weights are computed from the training fold only;
  - thresholds are chosen from out-of-fold training scores only, never from test labels;
  - the selection ignores test metrics;
  - the bootstrap is reproducible.

## Run cost (Phase 2.2 parallel GA)

New GA runs:
- no-token V0 for XGBoost, SVM and Isolation Forest (about 15 min);
- V1 for XGBoost and SVM on both feature sets (about 22 min).

Threshold tuning and the bootstrap take a few minutes. Total: about 40-45 minutes.

## Afterwards

- `docs/FINDINGS.md`: Phase 2.3 entry, including variants that did not help.
- `docs/ASSUMPTIONS.md`: weighting formula, threshold rule, selection rule, bootstrap settings.
- README: an "Optimised" column filled from the CV-chosen variants, with the paper and B baseline next to it.
- Phase 2.4 (ablation) follows; 2.5 re-benchmarks speed and accuracy together.
