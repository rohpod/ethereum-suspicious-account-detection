# Does the method work on Bitcoin? (Elliptic dataset)

Status: protocol fixed on 2026-12-01, before any test result was seen. Results follow below once the runs finish.

## The question

The paper (El-Attar et al., 2025) says its framework is robust and scalable. It tests it on one dataset only: 9,841 Ethereum accounts.
We cannot reuse the trained Ethereum model on another chain. The features are different.
So we test the **method** instead: Pipeline B (scale, PSO feature selection, SMOTE, GA-tuned XGBoost), rebuilt from scratch on a different cryptocurrency dataset.

## The dataset

Elliptic Data Set (Weber et al., 2019, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD '19 Workshop on Anomaly Detection in Finance).

- Each row is one Bitcoin **transaction**, not an account.
- 203,769 transactions. 4,545 are labelled illicit, 42,019 licit, the rest unknown.
- Each transaction has a time step from 1 to 49 (about two weeks each) and 165 anonymised features. Weber et al. describe the first 94 features (including the time step) as local information about the transaction and the remaining 72 as aggregated over neighbouring transactions.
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
