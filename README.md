# Ethereum Suspicious-Account Detection

Reproduction, benchmark and extension of El-Attar et al., *"An Optimized Framework for Detecting Suspicious Accounts in the Ethereum Blockchain Network"*, Cryptography 2025, 9, 63. The framework combines PSO feature selection, GA hyperparameter tuning and XGBoost/SVM/Isolation Forest classifiers. This repo adds a leakage-safe pipeline, speed/accuracy optimisation, tests of the paper's untested claims, and an on-chain risk registry (Solidity + Hardhat).

To our knowledge, no open-source implementation of the complete framework exists. This is a replication, not a new method.

**Status:** Phase 1 complete (tag `v1-baseline`, 2026-12-01, including the phase 1.9 rerun with the paper's 5-fold GA); Phase 2.0 complete; Phase 2.1 (profiling) done: a full Pipeline B run takes about 52 min, 97% of it GA, and SVM's GA alone is 59% (`results/phase2_1_profile_20261130_202132.md`). Phase 2.2 (speed) done: GA 2.9x faster with identical results (`results/phase2_2_speed_check_20261130_214336.md`). Phase 2 complete (tag `v2-optimised`): see `docs/PHASE2_SUMMARY.md`. Headline is now Pipeline B without the token columns (XGBoost F1 0.95); PSO and GA add nothing measurable (Phase 2.4).

## Results

Test accuracy. GA rows use stratified 5-fold CV for fitness (paper Section 5).

| Model | Stage | Paper | A (PSO, 22 features) | A (Table 2, 14 features) | Pipeline B (leakage-safe) | Optimised |
|---|---|---|---|---|---|---|
| XGBoost | default | 0.975 | 0.9967 | 0.9896 | 0.9945 | not yet run |
| XGBoost | GA | 0.992 | 0.9971 | 0.9912 | 0.9950 | not yet run |
| XGBoost | paper's tuned params | 0.992 | 0.9954 | 0.9889 | not run | not yet run |
| SVM | default | 0.744 | 0.9377 | 0.7005 | 0.9196 | not yet run |
| SVM | GA | 0.87 | 0.9886 | 0.9651 | 0.9762 | not yet run |
| SVM | paper's tuned params | 0.87 | 0.9883 | 0.9067 | not run | not yet run |
| Isolation Forest | default | 0.694 | 0.4395 | 0.4509 | 0.7399 | not yet run |
| Isolation Forest | GA | 0.824 | 0.4891 | 0.4894 | 0.3161 | not yet run |
| Isolation Forest | paper's tuned params | 0.824 | 0.3560 | 0.3533 | not run | not yet run |
| CART (Table 10) | default | 0.810 | 0.9935 | 0.9732 | 0.9828 | not yet run |
| LOF (Table 10) | default | 0.949 | 0.4349 | 0.4444 | 0.7022 | not yet run |

Sources: `results/phase1_8_benchmark_20261130_181023.{json,md}`, `results/phase1_9_paper_params_20261130_181020.json`, `results/phase2_0d_ladder_benchmark_20261130_191432.{json,md}`. "Paper's tuned params" trains the hyperparameters published in Tables 5-7 on our data without running GA, which separates pipeline differences from GA-search differences.

**Precision and recall, two readings (Pipeline A, PSO features).** The paper's Tables 8-9 put sklearn's `[[TN, FP], [FN, TP]]` into a `[[TP, FP], [FN, TN]]` layout, so its "precision" is benign recall and its "recall" is benign precision (an inference from the row totals 1,544 / 1,521). The benchmark reports both:

| Model | Stage | Paper P / R | A, suspicious class P / R | A, paper orientation P / R |
|---|---|---|---|---|
| XGBoost | GA | 0.992 / 0.993 | 0.9980 / 0.9961 | 0.9980 / 0.9961 |
| SVM | GA | 0.869 / 0.872 | 0.9896 / 0.9876 | 0.9895 / 0.9876 |
| Isolation Forest | GA | 0.824 / 0.827 | 0.1395 / 0.0039 | 0.9758 / 0.4940 |

For CART and LOF the paper-orientation reading is an assumption: their Table 10 numbers come from other papers, which may use the usual orientation.

- **Evaluation splits and comparability:** Pipeline A is tested on an unstratified, SMOTE-balanced test set in which 40.62% of rows are synthetic (1,245 of 3,065). Pipeline B tests on a natural-ratio set (1,803 accounts: 1,533 benign, 270 suspicious; no synthetic rows), where always predicting benign scores **0.8502**. Accuracy and precision are therefore not comparable between A and B; ROC-AUC and PR-AUC are the closest comparison.
- **Isolation Forest and LOF are below chance.** IF ROC-AUC is 0.1869 (default) and 0.2350 (GA) on A, and 0.1356 / 0.1966 on B: its anomaly score ranks benign accounts as more anomalous. The paper's IF matrices split about 46/54 and 50/50 across predicted classes, which does not fit contamination 0.1 / 0.3 on a random split (those settings should flag about 10% and 30% of rows; ours flags 10.9% at default). We record this and do not tune towards the paper's numbers.

### Replication caveats

Pipeline A is a best-effort replication, not an exact one:

- **Cleaning:** the paper's "851 instances of missing data across 25 features" matches the raw CSV exactly: `ERC20_most_rec_token_type` has 851 empty cells, and exactly 25 columns contain empties. Dropping those rows gives the paper's 8,990, but splits 7,640 benign / 1,350 suspicious, not the paper's 7,662 / 1,328. Sections 4.2.4-4.2.5 (15,324 after SMOTE, 12,259 / 3,065 split) need all 7,662 benign rows, so the paper's numbers cannot all hold on one dataset. We deliberately keep 9,012 rows (drop the 829 rows missing numeric ERC20 values; 7,662 / 1,350).
- **Feature subset:** our PSO selected 22 features, not the paper's 14 (Table 2). Three of the 22 are all-zero columns, so 19 are informative. The paper does not specify swarm size, c1, c2, SEG, or how continuous positions map to a subset (see `docs/ASSUMPTIONS.md`). The Table 2 column above runs the same pipeline on the paper's 14 features.
- **Token label proxy:** PSO selected `erc20_most_sent_token_type`. In the cleaned data a blank value occurs in 1,191 suspicious rows and no benign rows, so the rule "blank means suspicious" alone reaches accuracy 0.9824 / F1 0.9374 on A's cleaned data and 0.9895 / F1 0.9635 on B's test set. Removing the column (`results/phase1_9_token_proxy_20261130_191431.json`):

  | Variant | A XGBoost acc | A SVM acc | B XGBoost F1 | B SVM F1 |
  |---|---|---|---|---|
  | current PSO features | 0.9967 | 0.9377 | 0.9815 | 0.7800 |
  | same features minus the token column | 0.9876 | 0.7057 | 0.9481 | 0.4511 |
  | PSO rerun without both token columns | 0.9915 | 0.6728 | 0.9478 | 0.3983 |

  XGBoost barely moves; default SVM depends heavily on the column. Without the token columns PSO's best RMSE on A rises from 0.0976 to 0.1672 (paper: 0.3443), so the column explains part of the RMSE gap. The headline results keep the column, as the paper's Table A2 lists it as a feature.
- **Other unspecified settings:** GA crossover/mutation rates and fitness metric, SMOTE settings, XGBoost subsample, categorical encoding and seeds are our assumptions. The paper says the SVM kernel was searched, but Table 6 lists only C and gamma; we use RBF.
- **Pipeline order:** following the paper's numbers, SMOTE runs before the split in Pipeline A. Phase 2.0's Pipeline B splits first, applies SMOTE inside training folds only and keeps the test set natural.

Absolute scores should not be compared directly with the paper. See `docs/FINDINGS.md` for the full list of inconsistencies and `docs/PIPELINE_A_PLAN.md` for the audit behind phase 1.9.

## Setup

Requires Python 3.14

**macOS:** XGBoost needs the OpenMP runtime: `brew install libomp`.

```bash
git clone https://github.com/rohpod/ethereum-suspicious-account-detection.git
cd ethereum-suspicious-account-detection
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data:** not included. Place the dataset at `data/transaction_dataset.csv`. Download the Kaggle dataset linked in the paper's Data Availability Statement (see `docs/ASSUMPTIONS.md` for status and licence notes).

## Reproduction

Run in order. Times are wall-clock on an 8-core Mac (2026-11-30 run, serial GA); GA steps use 5-fold CV. Since Phase 2.2, GA runs in parallel and is 1.6-6.7x faster (all six GA runs: 102 min -> 36 min); see `docs/FINDINGS.md`.

```bash
# Phase 1: Pipeline A
python -m src.data              # 1. validate dataset shape, columns, missingness (<1 s)
python -m src.preprocess        # 2. clean numeric NaNs, z-score (<1 s)
python -m src.evaluate          # 3. verify the paper's confusion matrices and formulas (<1 s)
python -m src.pso               # 4. PSO feature selection (~40 s; cached in results/cache/pso_pipeline_a.json)
python -m src.pipeline_a        # 5. SMOTE, 80/20 split, default models (~10 s)

# 6. GA tuning on PSO features (cached in results/cache/ga_pipeline_a_<model>_pso.json)
python -m src.ga --model xgboost                            # ~4 min
python -m src.ga --model isolation_forest                   # ~7 min
python -m src.ga --model svm                                # ~41 min
# 7. GA tuning on the paper's Table 2 features (cached in ..._table2.json)
python -m src.ga --model xgboost --feature-set table2       # ~9 min
python -m src.ga --model isolation_forest --feature-set table2  # ~11 min
python -m src.ga --model svm --feature-set table2           # ~83 min
python -m src.ga --paper-params # 8. paper's tuned hyperparameters (Tables 5-7), both feature sets (~5 s)
python -m src.baselines         # 9. CART and LOF (Table 10) (~2 s)
python -m src.benchmark         # 10. master benchmark and consistency checks (~1 s)

# Phase 2.0: leakage ladder (L1 = SMOTE after split; B = fully leakage-safe)
python -m src.pipeline_b                                    # 11. default models on L1 and B (~5 s with PSO cache)
python -m src.pipeline_b --rung l1 --ga xgboost             # 12. ~5 min
python -m src.pipeline_b --rung b --ga xgboost              # 13. ~7 min
python -m src.pipeline_b --rung b --ga isolation_forest     #     ~12 min
python -m src.pipeline_b --rung b --ga svm                  #     ~31 min
python -m src.diagnostics --duplicates                      # 14. duplicate / train-test overlap diagnostic
python -m src.diagnostics --token-proxy                     # 15. token label-proxy diagnostic (~9 min)
python -m src.benchmark_ladder                              # 16. ladder benchmark table (~1 s)

# Phase 2.1: profile Pipeline B (no caches written)
python -m src.profiling                                     # 17. ~5 min (reduced GA budget); --full adds ~50 min

# Phase 2.2: check the parallel GA reproduces the serial results (no caches written)
python -m src.speed_check                                   # 18. ~36 min: full-budget GA for A and B, all three models

# Phase 2.3-2.4: accuracy variants and ablation (Pipeline B without token columns)
python -m src.accuracy                                      # 19. ~32 min
python -m src.ablation                                      # 20. ~10 min
python -m src.final_model                                   # 21. refit and check the final model (~5 s)
```

- **Caching:** PSO and GA results are cached in `results/cache/` keyed by a SHA-256 hash of configuration and data, and reused only on a matching hash (pass `--force` to recompute). The token diagnostic writes its own `pso_pipeline_{a,b}_no_token.json` caches and cannot overwrite the main PSO caches.
- **Tests:** `pytest -q` (161 passed, 2 skipped).
- **Speed (Phase 2.2):** GA evaluates each generation in parallel (`ga.n_workers: 0` = all cores) and reuses repeated hyperparameter sets. Results are identical to serial runs. Set `n_workers: 1` for serial. `RUN_SLOW_TESTS=1 pytest -q` also runs the slow real-data test.

## Repo map

- `config/config.yaml` — seeds, paths, PSO/GA budgets
- `data/` — gitignored
- `src/` — data, preprocess, pso, ga, models, evaluate, pipelines, bridge
- `notebooks/` — EDA only
- `results/` — one CSV/JSON per run
- `contracts/` — Hardhat project (Phase 4)
- `docs/` — FINDINGS, ASSUMPTIONS, QUESTIONS
- `tests/` — pytest
- `PLAN.md` — project plan and rules

## SDG mapping

SDG 16, target 16.4 (reducing illicit financial flows). To be confirmed with the project guide.

## Reference

El-Attar et al., Cryptography 2025, 9, 63.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

Development of this application was supported by Antigravity.

