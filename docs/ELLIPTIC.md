# Does the method work on Bitcoin? (Elliptic dataset)

Status: protocol fixed on 2026-12-01, before any test result was seen (committed first). Runs finished the same night.

**Short answer:** the method runs and gives good results on Bitcoin, but it is not better than plain XGBoost or Random Forest with default settings. PSO and GA add hours of compute and no measurable gain. On the realistic time-based split, every model, including the tuned one, fails after time step 43.

## The question

The paper (El-Attar et al., 2025) says its framework is robust and scalable. It tests it on one dataset only: 9,841 Ethereum accounts.
We cannot reuse the trained Ethereum model on another chain. The features are different.
So we test the **method** instead: Pipeline B (scale, PSO feature selection, SMOTE, GA-tuned XGBoost), rebuilt from scratch on a different cryptocurrency dataset.

## The dataset

Elliptic Data Set (Weber et al., 2019, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD '19 Workshop on Anomaly Detection in Finance).

- Each row is one Bitcoin **transaction**, not an account.
- 203,769 transactions. 4,545 are labelled illicit, 42,019 licit, the rest unknown.
- Each transaction has a time step from 1 to 49 and 165 anonymised features. Weber et al. describe 166 features: the first 94 (the time step column plus 93 others) as local information about the transaction and the remaining 72 as aggregated over neighbouring transactions.
- Licence: CC BY-NC-ND 4.0 (Attribution-NonCommercial-NoDerivatives 4.0 International), as listed in the Kaggle dataset metadata for kaggle.com/datasets/ellipticco/elliptic-data-set (checked 2026-12-01 via the public Kaggle API). The data are not committed to this repository.

## Protocol (fixed before looking at test results)

1. Keep labelled rows only (drop "unknown"). Illicit (class 1) is the positive class, label 1. Licit (class 2) becomes 0.
2. Two splits:
   - **Temporal (main)**: train on time steps 1-34, test on 35-49. This is the split used by Weber et al.
   - **Random (secondary)**: stratified random 80/20, seed 42. This shows how much the time split matters.
3. The time step is not a model input. The 165 other features are.
4. Fit the z-score scaler on the train rows only.
5. PSO feature selection on the train rows only, with Pipeline B's PSO settings (decision-tree RMSE fitness, 3-fold CV, SMOTE inside each fold, 30 particles, 50 iterations). PSO cache names: `elliptic_temporal`, `elliptic_random`.
6. Arms, all scored once on the untouched natural test set:
   - (a) XGBoost with the paper's default hyperparameters, all 165 features.
   - (b) XGBoost defaults, PSO features.
   - (c) PSO features + GA-tuned XGBoost (Pipeline B GA: population 50, 20 generations, roulette, stratified 5-fold CV on the natural train set, SMOTE inside each fold, fitness = illicit-class F1).
   - (d) Random Forest with scikit-learn defaults, all 165 features, trained on the natural train set without SMOTE (Weber et al. report Random Forest as their strongest non-graph model).
   - (e) Extra diagnostic: XGBoost defaults, all features, without SMOTE. It shows what SMOTE itself does here.
   - Arms (a)-(c) are fitted on the SMOTE'd train set, as Pipeline B does.
   - SVM and Isolation Forest are left out. SVM is too slow at about 30,000-37,000 training rows (on Ethereum, the SVM GA alone took 9 minutes with 12,000 rows, and SVM fit time grows by about 3.4x when rows double). The paper's best model is XGBoost anyway.
7. Metrics on the test set: illicit-class precision, recall, F1, PR-AUC, ROC-AUC, MCC, confusion counts, and a 95% bootstrap interval for F1 (2,000 resamples of the test set, seed 42, percentile method).
8. Temporal split only: illicit F1 for each test time step 35-49. Weber et al. report that all their models fail after a dark market shuts down at time step 43.

## Assumptions

| Item | Value | Why |
|---|---|---|
| PSO fitness subsample | PSO fitness uses a stratified random subsample of 10,000 train rows (seed 42). Everything else (scaler, GA, final fits) uses all train rows | One PSO fitness evaluation on all ~30,000 temporal train rows took about 10 s; PSO runs about 1,530 of them, so over 4 hours per split. On 10,000 rows it takes about 2.5 s, about 1 hour per split |
| Feature names | `local_02` ... `local_94` (93 columns after the time step) and `agg_01` ... `agg_72` | The raw file has no header. Names follow Weber et al.'s local / aggregated description |
| Random Forest settings | scikit-learn defaults (100 trees), seed 42, natural train set | The task asked for defaults. Weber et al. used their own settings, so our Random Forest is a sanity baseline, not a reproduction |
| Edge list | Not used | The paper's method uses tabular features only |
| GA search space, defaults, seed | Same as the Ethereum runs (config/config.yaml) | Test the method unchanged |

## Results

Files: `results/ext_elliptic_all_20261201_002958.{json,md}` (both splits, rebuilt from the PSO and GA caches), `results/ext_elliptic_temporal_20261201_002838.json` and `results/ext_elliptic_random_20261201_002917.json` (the runs that did the compute; identical test metrics). Caches: `results/cache/pso_elliptic_*.json`, `results/cache/ga_elliptic_*_xgboost_pso.json`. Run with `python -m src.elliptic`.

Data: 46,564 labelled transactions (4,545 illicit, 42,019 licit). No missing values. These counts match Weber et al.

All numbers below are for the illicit class on the untouched test set. F1 interval = 95% bootstrap.

### Temporal split (main): train steps 1-34, test steps 35-49

Train 29,894 rows (3,462 illicit). Test 16,670 rows (1,083 illicit, 6.5%).

| Arm | Features | Precision | Recall | F1 [95% CI] | PR-AUC | ROC-AUC | MCC |
|---|---:|---:|---:|---|---:|---:|---:|
| (a) XGBoost defaults, all features | 165 | 0.936 | 0.726 | 0.817 [0.799, 0.835] | 0.815 | 0.938 | 0.814 |
| (b) XGBoost defaults, PSO features | 84 | 0.907 | 0.729 | 0.808 [0.789, 0.827] | 0.825 | 0.949 | 0.802 |
| **(c) PSO + GA-tuned XGBoost (the method)** | 84 | 0.887 | 0.729 | **0.800 [0.781, 0.819]** | 0.812 | 0.940 | 0.792 |
| (d) Random Forest defaults, no SMOTE | 165 | 0.948 | 0.722 | 0.820 [0.801, 0.838] | 0.793 | 0.930 | 0.817 |
| (e) XGBoost defaults, no SMOTE | 165 | 0.881 | 0.729 | 0.798 [0.778, 0.817] | 0.799 | 0.928 | 0.789 |

Confusion counts for (c): TP 789, FP 101, FN 294, TN 15,486.

Illicit F1 before and after the dark market shutdown (test steps pooled):

| Arm | Steps 35-42 (914 illicit) | Steps 43-49 (169 illicit) |
|---|---:|---:|
| (a) XGBoost defaults | 0.910 | 0.030 |
| (b) XGBoost, PSO features | 0.906 | 0.028 |
| (c) PSO + GA XGBoost | 0.899 | 0.035 |
| (d) Random Forest | 0.910 | 0.031 |
| (e) XGBoost, no SMOTE | 0.900 | 0.026 |

From step 43 on, recall is about 2% for every arm: the models catch 3-4 of 169 illicit transactions. The per-step table is in the results `.md` file.

### Random split (secondary): stratified 80/20, seed 42

Train 37,251 rows (3,636 illicit). Test 9,313 rows (909 illicit).

| Arm | Features | Precision | Recall | F1 [95% CI] | PR-AUC | ROC-AUC | MCC |
|---|---:|---:|---:|---|---:|---:|---:|
| (a) XGBoost defaults, all features | 165 | 0.988 | 0.921 | 0.953 [0.943, 0.963] | 0.987 | 0.998 | 0.949 |
| (b) XGBoost defaults, PSO features | 84 | 0.980 | 0.927 | 0.953 [0.943, 0.963] | 0.986 | 0.997 | 0.949 |
| **(c) PSO + GA-tuned XGBoost (the method)** | 84 | 0.986 | 0.930 | **0.957 [0.947, 0.966]** | 0.986 | 0.997 | 0.953 |
| (d) Random Forest defaults, no SMOTE | 165 | 0.996 | 0.868 | 0.928 [0.915, 0.940] | 0.979 | 0.996 | 0.923 |
| (e) XGBoost defaults, no SMOTE | 165 | 0.993 | 0.921 | 0.955 [0.945, 0.965] | 0.988 | 0.998 | 0.952 |

### PSO and GA

| | Temporal | Random |
|---|---|---|
| PSO features kept | 84 of 165 (48 local, 36 aggregated) | 84 of 165 (52 local, 32 aggregated) |
| PSO RMSE (best / all features / always-licit) | 0.149 / 0.165 / 0.340 | 0.166 / 0.182 / 0.312 |
| GA best CV illicit F1 (5-fold, train only) | 0.967 | 0.953 |
| GA test illicit F1 | 0.800 | 0.957 |
| GA evaluations | 663 | 663 |
| GA best params | n_estimators 143, max_depth 5, learning_rate 0.32, gamma 0.0, min_child_weight 1.63, colsample_bytree 0.72, reg_lambda 7.29 | n_estimators 235, max_depth 8, learning_rate 0.12, gamma 0.0, min_child_weight 5.09, colsample_bytree 0.49, reg_lambda 8.77 |

### Run time

Apple M2 (4 performance + 4 efficiency cores). Both splits ran at the same time, sharing the machine with other jobs.

| | Temporal | Random |
|---|---:|---:|
| PSO (serial, 10,000-row fitness subsample) | 54.9 min | 47.1 min |
| GA (8 workers) | 30.4 min | 38.9 min |
| Everything else (load, scale, SMOTE, 5 final fits, bootstrap) | about 1 min | about 1 min |
| Wall time, start to finish | 85.8 min | 86.4 min |

For comparison, the Ethereum Pipeline B XGBoost GA took 1.1 min (docs/FINDINGS.md, Phase 2.2) on 12,000 rows and 22 features.

## What published work reports (verified)

Weber et al. 2019, Table 1 (checked 2026-12-01 at ar5iv.labs.arxiv.org/html/1908.02591), same temporal split (train steps 1-34, test 35-49), illicit class:

| Model (Weber et al.) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Random Forest, all features (AF) | 0.956 | 0.670 | 0.788 |
| Random Forest, AF + node embeddings | 0.971 | 0.675 | 0.796 |
| Logistic Regression, AF | 0.404 | 0.593 | 0.481 |
| MLP, AF | 0.694 | 0.617 | 0.653 |
| GCN | 0.812 | 0.512 | 0.628 |
| EvolveGCN (their Table 2) | 0.850 | 0.624 | 0.720 |

Weber et al. also write that a dark market closed at time step 43 and that all their methods perform poorly after it. We see the same.

Our all-feature models (F1 0.80-0.82) are in the same range as their Random Forest (0.788). They are not directly comparable: Weber et al. used their own Random Forest settings and give no intervals. Weber et al. describe 166 features (94 local + 72 aggregated), which includes the time step column; we do not use the time step as an input.

## Does the method work on Bitcoin?

Judged against the paper:

1. **It runs and it is good, in absolute terms.** On the random split, the method reaches illicit F1 0.957. On the temporal split it reaches 0.800, close to Weber et al.'s best non-graph model (0.788-0.796).
2. **But PSO and GA add nothing measurable.** The paper's central claim is that PSO feature selection and GA tuning improve XGBoost (Ethereum: F1 0.975 default to 0.992 tuned, Tables 8-9). On Elliptic:
   - Temporal: plain XGBoost on all features scores 0.817; the full method scores 0.800. Random Forest with defaults scores 0.820. All intervals overlap.
   - Random: 0.953 (plain) vs 0.957 (method). The intervals overlap almost completely.
   - PSO halves the feature count (165 to 84) without losing accuracy. That is a real but modest benefit (smaller model). It is not the accuracy gain the paper reports.
3. **The GA's cross-validation score is misleading under time drift.** GA cross-validation reported F1 0.967 on the temporal train set. The test F1 was 0.800. Random 5-fold CV mixes time steps, so it cannot see the drift. On the random split, CV (0.953) and test (0.957) agree.
4. **The paper's robustness claim does not survive a time-based test.** After step 43 (dark market shutdown), every model, tuned or not, finds about 2% of illicit transactions. Tuning does not help here: the problem is that new kinds of illicit behaviour appear that were not in the training data.
5. **SMOTE helps a little, maybe.** XGBoost with SMOTE (0.817) vs without (0.798) on the temporal split; intervals overlap, and on the random split there is no difference.

**Verdict:** the method generalises in the sense that it works on a second cryptocurrency dataset. It does not generalise in the sense the paper implies: the optimisation steps (PSO, GA) do not improve on untuned baselines, and no version of the method is robust to change over time.

## Limitations

- **Transactions, not accounts.** Elliptic labels Bitcoin transactions. The paper detects Ethereum accounts. The task is related but not the same.
- **Anonymised features.** We cannot say what the selected features mean, or compare them with the paper's Table 2.
- **Temporal drift.** The temporal test is much harder than the random one (F1 0.80 vs 0.96). The paper only ever uses a random split. Its numbers are closer to our random-split setting, which overstates real-world performance.
- **PSO subsample.** PSO fitness used 10,000 of the train rows (see Assumptions). A full-data PSO might pick different features; given that PSO and all-feature results are within noise, this is unlikely to change the verdict.
- **One seed.** Each arm was run once with seed 42. Differences of 0.01-0.02 in F1 are inside the bootstrap intervals and should not be read as real.
- **No graph features.** We ignore the edge list, as the paper's method does. Graph methods are a different question.
- **XGBoost only.** SVM was left out for speed; Isolation Forest was poor on Ethereum and is not tested here.
- **Licence.** CC BY-NC-ND 4.0: non-commercial use, no redistribution of modified data. We do not redistribute the data.
