# Findings

<!-- template: ## YYYY-MM-DD: title / What / Why / Number / Surprise -->

## 2026-10-04: Phase 1.1 Data loading, feature audit, and paper replication validation

- **What:** Executed `python -m src.data` loading `data/transaction_dataset.csv` with configuration in `config/config.yaml`; output saved to `results/phase1_1_data_validation_20261003_204929.json`.
- **Why:** Verify raw dataset properties against claims in El-Attar et al. (Cryptography 2025, 9, 63 Section 4.1 & Table A2) before implementing downstream cleaning and modeling.
- **Number:**
  - Raw shape: 9,841 rows, 51 columns.
  - Class distribution: 7,662 benign (0), 2,179 suspicious (1).
  - Feature count: 47 candidate features (45 numeric, 2 categorical token types); 3 identifier columns (`unnamed_0`, `index`, `address`); 1 label (`flag`).
  - Columns minus Address and FLAG: 49. (The idea that the paper's reported 49 features derives from `51 - Address - FLAG` remains an unconfirmed hypothesis).
  - Missingness: 22,635 missing cells across 25 columns. 2,720 rows with any missing value (1,891 benign, 829 suspicious). *Correction (2026-11-30): these pandas counts include the real token name `None`, which pandas parses as missing. Literal empty cells touch 860 rows (31 benign, 829 suspicious); see the Phase 1.9 entry.*
  - Label-linked missingness: Exactly 829 rows have missing values across all 23 numeric ERC20 features, and 100% of these rows (829/829) belong to the suspicious class (FLAG = 1). Conversely, the 1,891 benign rows with NaNs have missing values exclusively in the two categorical token columns.
  - Categorical token columns: `'erc20_most_sent_token_type'` (2,697 NaNs, 1,191 whitespace-only, 4,399 '0's) and `'erc20_most_rec_token_type'` (871 NaNs, 21 whitespace-only, 4,399 '0's). *Correction (2026-11-30): the NaN counts are 841 empty + 1,856 `None` and 851 empty + 20 `None`.*
  - Duplicate addresses: 25 duplicate addresses (50 rows total, all with FLAG = 0; 0 cross-label conflicts).
  - Duplicate feature vectors: 546 duplicate feature+label vectors (excluding ID columns).
  - Constant columns: 7 features have zero variance (all 0.0 across all non-null entries).
  - Timestamps: No absolute timestamps or block numbers exist; all time features measure relative intervals/durations in minutes.
  - Wall-clock runtime: 0.085s total (load 0.033s, split 0.004s, validate 0.034s, token encode 0.013s).
- **Surprise:**
  1. Label distribution off-by-one: Paper Section 4.1 states 7,663 benign and 2,178 suspicious accounts. The raw dataset contains 7,662 benign and 2,179 suspicious accounts. Notably, paper Section 4.2.4 gives the post-cleaning benign count as 7,662, which exactly equals the raw CSV benign count.
  2. Missing data drops almost exclusively suspicious accounts: Dropping numeric ERC20 missing values removes 829 suspicious accounts and 0 benign accounts.
  3. Duplicate addresses exist in raw data: 25 address duplicates exist despite the paper's claim in Section 4.1 that duplicates were removed.

## 2026-10-04: Phase 1.2 Cleaning and scaling (Pipeline A)

- **What:** Executed `python -m src.preprocess` with config in `config/config.yaml`; output saved to `results/phase1_2_cleaning_scaling_20261003_211147.json`.
- **Why:** Implement and verify data cleaning (dropping numeric NaNs) and z-score standardization according to paper Sections 4.2.1, 4.2.2, Figure 3, and Algorithm 6.
- **Number:**
  - Raw: 9,841 rows (7,662 benign, 2,179 suspicious).
  - Cleaned: 9,012 rows (7,662 benign, 1,350 suspicious), dropping 829 rows.
  - Target comparison: Benign count matches paper Section 4.2.4 (7,662) exactly ($\Delta = 0$). Cleaned suspicious count is 1,350 vs paper's 1,328 ($\Delta = +22$). Dropped rows count is 829 vs paper's 851 ($\Delta = -22$).
  - Missingness structure: Exactly 829 rows dropped, all belonging to class 1 (suspicious). Missingness in the 23 numeric ERC20 features is all-or-nothing (every dropped row has all 23 numeric ERC20 columns NaN). Including the 2 token columns, this confirms the paper's count of "25 features" with missing data.
  - Label proxy: Dropping numeric NaNs removes exclusively suspicious accounts (100% suspicious, 0% benign), confirming that missingness is heavily label-linked (critical context for Phase 3.1).
  - Naive dropna impact: Naive `df.dropna()` drops 2,720 rows leaving only 7,121 rows (5,771 benign, 1,350 suspicious), erroneously removing 1,891 benign accounts due to missing token names. *Correction (2026-11-30): most of those 1,891 rows hold the token name `None`, not a missing value; only 31 benign rows have a literal empty cell.*
  - Duplicates: On raw data, duplicate feature vectors by class: all 47 features = 523 suspicious, 23 benign; numeric 45 features = 523 suspicious, 30 benign. On cleaned data: all 47 features = 243 suspicious, 23 benign; numeric 45 features = 243 suspicious, 30 benign (important note for Phase 2.0).
  - Scaler check: 7 constant columns remain and scale cleanly to 0.0 with 0 NaNs (`scale_ = 1.0`). Non-constant columns: max $|mean| = 1.39 \times 10^{-16}$, min std $= 1.0$, max std $= 1.0$.
  - Pipeline runtime: 0.094s total (load 0.033s, split 0.004s, clean 0.027s, encode 0.016s, scale 0.013s).
- **Surprise:**
  1. Section 3 Items 3 & 4 confirmed: Cleaning removes exclusively suspicious accounts (829 lost from suspicious, 0 from benign), confirming Item 3. The class count shift between raw (7,662/2,179) and post-cleaning (7,662/1,350) is driven entirely by suspicious account loss, confirming Item 4.
  2. Unexplained +22 suspicious gap: The paper reports 1,328 suspicious accounts after cleaning (851 dropped). The CSV has 1,350 suspicious accounts remaining after dropping all numeric NaNs, leaving an unexplained difference of 22 suspicious accounts. *Superseded (2026-11-30): the 851 is explained; see the Phase 1.9 entry.*
  3. Paper claim of duplicate removal NOT confirmed: The paper claims duplicate addresses were removed in Section 4.1. However, 25 duplicate address pairs (50 rows, all benign) remain in the CSV; removing them would drop benign rows to 7,637, contradicting the paper's post-cleaning count of 7,662 benign accounts.

## 2026-10-04: Phase 1.3 Confusion matrix audit and evaluation harness verification

- **What:** Executed `python -m src.evaluate` analyzing the six paper confusion matrices from Tables 8-9 and Figures 9-14; output saved to `results/phase1_3_paper_confusion_check_20261003_213041.json`.
- **Why:** Investigate Section 3 item 5 (apparent test-set class total discrepancy across models) and verify formula replication for accuracy, MAE, precision, recall, and F1.
- **Number:**
  - Total test samples: $N = 3,065$ across all six models.
  - Printed row sums invariant: $TP + FP = 1,544$ and $TN + FN = 1,521$ across all six confusion matrices without exception.
  - Formula precision: Equations 12-15 applied to the printed cells reproduce reported Accuracy, Precision, Recall, and F1 within $0.00086$ ($\le 0.002$ tolerance) across all six models.
  - MAE alignment: Recomputed MAE matches reported values within $0.006$ (discrepancy explained entirely by the paper rounding MAE to 2 decimal places, e.g. $0.0248 \rightarrow 0.03$, $0.2551 \rightarrow 0.26$, $0.0078 \rightarrow 0.01$).
  - Section 3 item 5 resolution: Under the standard reading (where $TP + FN$ represents actual positive accounts), positive totals appeared to fluctuate wildly between 1,528 and 1,788. Under the printed row reading, $TP + FP = 1,544$ and $TN + FN = 1,521$ are perfectly constant across all models.
- **Surprise:**
  1. Section 3 item 5 confirmed as explained by labelling, not an inconsistent test set: The test set was fixed ($1,544$ benign and $1,521$ suspicious, matching Section 5 text). The apparent contradiction arose because the authors interpreted scikit-learn's standard confusion matrix layout `[[TN, FP], [FN, TN]]` as `[[TP, FP], [FN, TN]]` (inferred from the cell identities and sums).
  2. Reported "Precision" and "Recall" in Tables 8-9 mathematically track the benign class (1,544) under standard definitions, though presented as general detection performance.

## 2026-10-04: Phase 1.4 Particle Swarm Optimization (Pipeline A feature selection)

- **What:** Executed `python -m src.pso` on the full cleaned and scaled dataset (9,012 accounts, 47 features); output saved to `results/phase1_4_pso_20261003_220124.json` and cached to `results/cache/pso_pipeline_a.json`.
- **Why:** Implement and evaluate PSO feature selection per paper Section 4.2.3, Equations 2-11, Algorithm 1, Figure 4, and Table 2 under Pipeline A semantics.
- **Number:**
  - Selected features: 22 features selected vs paper's 14 features ($\Delta = +8$).
  - Best RMSE: 0.0976 after 50 iterations vs paper reported 0.3443 (substantially lower error; RMSE 0.0976 corresponds to ~99.0% CV accuracy on hard labels, whereas RMSE 0.3443 implies ~88.1% accuracy).
  - Majority baseline RMSE: 0.3870 (always-predicting-benign baseline on 1,350 suspicious / 9,012 total accounts, $\sqrt{1350/9012}$).
  - All 47 features RMSE: 0.1214 (DecisionTreeClassifier 3-fold CV with all features).
  - Table 2 features RMSE:
    - Candidate 1 (with `erc20_uniq_sent_addr`): 0.1914.
    - Candidate 2 (with `erc20_uniq_sent_addr_1`): 0.1920.
    - 13 unambiguous features: 0.1932.
  - Table 2 overlap:
    - Unambiguous features overlap: 6 of 13 matched (`time_diff_between_first_and_last_mins`, `unique_received_from_addresses`, `unique_sent_to_addresses`, `avg_val_sent`, `total_erc20_tnxs`, `erc20_total_ether_sent`), Jaccard similarity = 0.2069.
    - Ambiguous candidate resolution: For `Unique ERC20 Sent address`, Candidate 1 (`erc20_uniq_sent_addr`) was selected by PSO, while Candidate 2 (`erc20_uniq_sent_addr_1`) was not. Including Candidate 1 brings total Table 2 overlap to 7 of 14 features (50.0%).
    - Missing from Table 2: 7 features (`avg_min_between_received_tnx`, `sent_tnx`, `received_tnx`, `total_transactions_including_tnx_to_create_contract`, `erc20_min_val_sent`, `erc20_max_val_sent`, `erc20_avg_val_sent`).
    - Extra features: 16 features selected by PSO not in Table 2 (including `erc20_most_sent_token_type`, `total_ether_sent`, `total_ether_received`, `min_val_sent`, etc.).
  - Fitness evaluations: 1,530 total (30 initial swarm + 50 iterations $\times$ 30 particles).
  - Wall-clock runtime: 39.63s for PSO optimization (39.85s total pipeline).
- **Surprise:**
  1. Selected subset does not match Table 2 exactly: PSO selected 22 features with an overlap of 6/13 unambiguous (7/14 including Candidate 1). This confirms the expectation in PLAN.md Section 10 Phase 1.4 ("Compare the subset with Table 2 (overlap, not equality); target size about 14").
  2. Optimization significantly outperforms paper reported fitness: Best RMSE achieved is 0.0976 vs paper's 0.3443. Evaluating the paper's Table 2 features directly yields RMSE 0.1914, which is also lower than 0.3443. This indicates the paper either used a weaker classifier for PSO fitness evaluation (e.g. shallow tree, linear model, or different CV split) or terminated early.
  3. Algorithm 1 oddities confirmed (Section 3 Item 7):
     - Line 5 uses `>` ("if fitness(x) > fitness(x*)") despite the text stating "search for the minimum objective function value" and reporting RMSE minimization.
     - Line 7 reassigns `x**_i = x*_i` locally per particle rather than updating a global swarm best $g^*$.
     - Line 9 loops `d = 1 to iteration` rather than over feature dimensions $d = 1 \dots D$.
     - No discretization threshold (e.g. $> 0.5$) or empty-subset penalty is specified in the text or algorithm.
  4. Caching: Deterministic caching verified (`results/cache/pso_pipeline_a.json`), reducing re-runs from ~40s to ~0.001s with hash validation.

## 2026-10-04: Phase 1.5 SMOTE, split, and default baselines (Pipeline A)

- **What:** Executed `python -m src.pipeline_a` with config in `config/config.yaml`; output saved to `results/phase1_5_pipeline_a_defaults_20261004_031101.json`.
- **Why:** Implement SMOTE balancing and train/test split in `src/preprocess.py`, then benchmark default XGBoost, SVM, and Isolation Forest models on both PSO-selected features (22 features) and paper Table 2 reference features (14 features) per paper Sections 4.2.4, 4.2.5, and Table 8 under Pipeline A order.
- **Number:**
  - SMOTE balance: Raw cleaned data (9,012 rows: 7,662 benign, 1,350 suspicious) balanced to exactly 15,324 rows (7,662 benign, 7,662 suspicious), adding exactly 6,312 synthetic suspicious rows. Matches paper Section 4.2.4 figure (15,324 total, 7,662 each) with $\Delta = 0$.
  - Train/test split: Unstratified 80/20 split (`seed=42`, `shuffle=True`, `stratify=None`) yields exactly 12,259 train and 3,065 test rows, matching paper Section 4.2.5 figures (12,259 / 3,065) with $\Delta = 0$.
  - Test class balance: 1,530 benign (0) and 1,535 suspicious (1) vs paper's reported 1,544 benign and 1,521 suspicious ($\Delta = -14$ benign, $+14$ suspicious).
  - Test set synthetic leakage (PLAN.md Section 3 Item 1): Exactly 1,245 of the 3,065 test accounts (40.6%) are synthetic rows generated by SMOTE prior to the split. Among the 1,535 suspicious test accounts, 1,245 (81.1%) are synthetic samples; only 290 real suspicious accounts remain in the test set.
  - Baseline Model Performance on PSO feature set (22 features) vs paper Table 8 defaults:
    - XGBoost: Accuracy = 0.9967 (paper: 0.975, $\Delta = +0.0217$), Precision = 0.9993 (paper: 0.97, $\Delta = +0.0293$), Recall = 0.9941 (paper: 0.98, $\Delta = +0.0141$), F1 = 0.9967 (paper: 0.975, $\Delta = +0.0217$), AUC = 0.9999 (paper: 0.97, $\Delta = +0.0299$), MAE = 0.0033. Confusion matrix: `[[1529, 1], [9, 1526]]`.
    - SVM: Accuracy = 0.9377 (paper: 0.744, $\Delta = +0.1937$), Precision = 0.9275 (paper: 0.826, $\Delta = +0.1015$), Recall = 0.9498 (paper: 0.713, $\Delta = +0.2368$), F1 = 0.9385 (paper: 0.765, $\Delta = +0.1735$), AUC = 0.9698 (paper: 0.71, $\Delta = +0.2598$), MAE = 0.0623. Confusion matrix: `[[1416, 114], [77, 1458]]`.
    - Isolation Forest: Accuracy = 0.4395 (paper: 0.694, $\Delta = -0.2545$), Precision = 0.2269 (paper: 0.732, $\Delta = -0.5051$), Recall = 0.0495 (paper: 0.683, $\Delta = -0.6335$), F1 = 0.0813 (paper: 0.707, $\Delta = -0.6257$), AUC = 0.1869 (paper: 0.53, $\Delta = -0.3431$), MAE = 0.5605. Confusion matrix: `[[1271, 259], [1459, 76]]`.
  - Baseline Model Performance on Table 2 reference feature set (14 features) vs paper Table 8 defaults:
    - XGBoost: Accuracy = 0.9896 (paper: 0.975, $\Delta = +0.0146$), Precision = 0.9883 (paper: 0.97, $\Delta = +0.0183$), Recall = 0.9909 (paper: 0.98, $\Delta = +0.0109$), F1 = 0.9896 (paper: 0.975, $\Delta = +0.0146$), AUC = 0.9992 (paper: 0.97, $\Delta = +0.0292$), MAE = 0.0104. Confusion matrix: `[[1512, 18], [14, 1521]]`.
    - SVM: Accuracy = 0.7005 (paper: 0.744, $\Delta = -0.0435$), Precision = 0.6409 (paper: 0.826, $\Delta = -0.1851$), Recall = 0.9140 (paper: 0.713, $\Delta = +0.2010$), F1 = 0.7535 (paper: 0.765, $\Delta = -0.0115$), AUC = 0.8208 (paper: 0.71, $\Delta = +0.1108$), MAE = 0.2995. Confusion matrix: `[[744, 786], [132, 1403]]`.
    - Isolation Forest: Accuracy = 0.4509 (paper: 0.694, $\Delta = -0.2431$), Precision = 0.2658 (paper: 0.732, $\Delta = -0.4662$), Recall = 0.0547 (paper: 0.683, $\Delta = -0.6283$), F1 = 0.0908 (paper: 0.707, $\Delta = -0.6162$), AUC = 0.3223 (paper: 0.53, $\Delta = -0.2077$), MAE = 0.5491. Confusion matrix: `[[1298, 232], [1451, 84]]`.
  - Consistency checks: All passed (`class_totals_consistent_across_models` pos=1535, neg=1530; `accuracy_recomputed_matches_reported`).
  - Total pipeline runtime: 5.20s across both feature sets.
- **Surprise:**
  1. The paper's counts (15,324 / 12,259 / 3,065) are exactly reproducible with SMOTE applied before the split, which is consistent with Section 3 item 1. Whether the authors did this is an inference, since Section 5 says SMOTE was applied only to training folds.
  2. SVM results are very sensitive to the feature set (accuracy 0.9377 on our 22 PSO features, 0.7005 on Table 2's 14). Neither feature set reproduces the paper's SVM default (accuracy 0.744) with a consistent precision/recall pattern, so we cannot say which feature set the paper used.
  3. Default Isolation Forest failure explained by contamination parameter: With `contamination=0.1`, Isolation Forest flags only ~10% of samples as anomalous (predicting ~335 anomalies out of 3,065 test points). But the test set is 50.1% suspicious (1,535/3,065). Predicting only ~10% positive guarantees recall $\le 0.055$ and accuracy $\approx 0.44-0.45$. In paper Table 7, GA tuning adjusts contamination from 0.1 to 0.3, partially mitigating this under-prediction.
  4. Test set class split near-exact match: Unstratified 80/20 random split (`seed=42`) produces 1,530 benign and 1,535 suspicious, matching the paper's reported 1,544 benign and 1,521 suspicious within 14 samples without requiring artificial split manipulation.

## 2026-10-04: Phase 1.6 GA hyperparameter tuning (Pipeline A)

- **What:** Implemented Genetic Algorithm hyperparameter optimization (`src/ga.py`) using DEAP `eaSimple` semantics (pop 50, 20 generations, stratified 3-fold CV on train split). Ran budget probes on all 3 models. Ran full GA for XGBoost (`results/phase1_6_ga_xgboost_20261004_034834.json`, logbook CSV `results/phase1_6_ga_xgboost_20261004_034834_logbook.csv`), Isolation Forest (`results/phase1_6_ga_isolation_forest_20261004_035452.json`, logbook CSV `results/phase1_6_ga_isolation_forest_20261004_035452_logbook.csv`), and SVM (`results/phase1_6_ga_svm_20261004_042747.json`, logbook CSV `results/phase1_6_ga_svm_20261004_042747_logbook.csv`).
- **Why:** Replicate GA-based hyperparameter optimization per paper Section 4.3, Algorithm 2, and Tables 4-7, and evaluate the resulting tuned models on the test set.
- **Number:**
  - Budget Probe Measurements (pop=4, gen=1):
    - XGBoost: 4 evals, elapsed 1.18s, 0.2941 s/eval; est. 1000 evals: 294.1s (4.90 min); est. ~600 evals: 176.5s (2.94 min). Under 30 min: True.
    - Isolation Forest: 7 evals, elapsed 3.51s, 0.5010 s/eval; est. 1000 evals: 501.0s (8.35 min); est. ~600 evals: 300.6s (5.01 min). Under 30 min: True.
    - SVM: 7 evals, elapsed 13.99s, 1.9979 s/eval; est. 1000 evals: 1997.9s (33.30 min); est. ~600 evals: 1198.7s (19.98 min). 1000 evals exceeds 30 min threshold.
  - Paper Table 4 N_evals reference:
    - N_evals per generation: Gen 0: 50, Gen 1: 33, Gen 2: 30, Gen 3: 32, Gen 4: 32, Gen 5: 29, Gen 6: 23, Gen 7: 24, Gen 8: 20, Gen 9: 34, Gen 10: 28, Gen 11: 21, Gen 12: 31, Gen 13: 38, Gen 14: 28, Gen 15: 27, Gen 16: 25, Gen 17: 25, Gen 18: 33, Gen 19: 22, Gen 20: 31.
    - Total evaluations in Table 4: Exactly **616**.
  - XGBoost GA Optimization:
    - Best CV accuracy: 0.99551 (generation 12).
    - Total evaluations: 663 across 20 generations (vs Table 4's 616).
    - Tuned Hyperparameters: `n_estimators: 249` (paper Table 5: 79; default: 100), `gamma: 0.0` (paper: 0.28; default: 0.0), `min_child_weight: 1.0` (paper: 1.94; default: 1), `colsample_bytree: 0.5687` (paper: 0.58; default: 1.0), `max_depth: 9` (paper: 5; default: 6), `reg_lambda: 6.7872` (paper: 0.77; default: 1.0), `learning_rate: 0.8608` (paper: 0.55; default: 0.3).
    - Search bounds check: `gamma: 0.0` sits on lower bound 0.0, `min_child_weight: 1.0` sits on lower bound 1.0; other parameters strictly interior.
    - Test Set Evaluation (scalar metrics):
      - Accuracy: 0.99706 (paper Table 9: 0.992, $\Delta = +0.0051$; Phase 1.5 default: 0.99674, $\Delta = +0.00033$).
      - Precision: 1.00000 (paper Table 9: 0.992, $\Delta = +0.0080$; Phase 1.5 default: 0.99935, $\Delta = +0.00065$). Note: paper reported precision/recall mathematically track the benign class per Phase 1.3 finding.
      - Recall: 0.99414 (paper Table 9: 0.993, $\Delta = +0.0011$; Phase 1.5 default: 0.99414, $\Delta = 0.0$).
      - F1-Score: 0.99706 (paper Table 9: 0.992, $\Delta = +0.0051$; Phase 1.5 default: 0.99673, $\Delta = +0.00033$).
      - ROC-AUC: 0.99994 (paper Table 9: 0.99, $\Delta = +0.0099$; Phase 1.5 default: 0.99995).
      - MAE: 0.00294 (paper Table 9: 0.01, $\Delta = -0.0071$; Phase 1.5 default: 0.00326).
  - SVM GA Optimization:
    - Best CV accuracy: 0.98613 (generation 0).
    - CV fitness range across generations: Gen 0 avg is 0.93908 (min 0.82731, max 0.98613); generational averages range from 0.93439 to 0.96953; max is 0.98613 throughout.
    - Total evaluations: 629 across 20 generations (vs Table 4's 616).
    - Runtime: GA optimization took 1366.34s (22.77 minutes); test evaluation took 0.72s.
    - Tuned Hyperparameters: `C: 49.9175` (paper Table 6: 10.92; default: 0.1), `gamma: 5.9705` (paper Table 6: 13.262; default: 0.1).
    - Search bounds check: $C \in [0.01, 100]$ (log10 gene $1.698 \in [-2, 2]$), $\gamma \in [0.001, 20]$ (log10 gene $0.776 \in [-3, 1.30103]$). Neither parameter sits on a search-space bound.
    - Test Set Evaluation (scalar metrics):
      - Accuracy: 0.98825 (paper Table 9: 0.87, $\Delta = +0.1183$; Phase 1.5 default: 0.93768, $\Delta = +0.05057$).
      - Precision: 0.98700 (paper Table 9: 0.869, $\Delta = +0.1180$; Phase 1.5 default: 0.92748, $\Delta = +0.05952$). Note: paper reported precision/recall mathematically track the benign class per Phase 1.3 finding.
      - Recall: 0.98958 (paper Table 9: 0.872, $\Delta = +0.1176$; Phase 1.5 default: 0.94984, $\Delta = +0.03974$).
      - F1-Score: 0.98829 (paper Table 9: 0.87, $\Delta = +0.1183$; Phase 1.5 default: 0.93853, $\Delta = +0.04976$).
      - ROC-AUC: 0.99800 (paper Table 9: 0.86, $\Delta = +0.1380$; Phase 1.5 default: 0.96978, $\Delta = +0.02821$).
      - MAE: 0.01175 (paper Table 9: 0.13, $\Delta = -0.1183$; Phase 1.5 default: 0.06232, $\Delta = -0.05057$).
  - Isolation Forest GA Optimization:
    - Best CV accuracy: 0.49474 (generation 2).
    - Total evaluations: 637 across 20 generations (vs Table 4's 616).
    - Tuned Hyperparameters: `contamination: 0.01` (paper Table 7: 0.3; default: 0.1), `max_samples: 64` (paper Table 7: 1000; default: 256), `n_estimators: 300` (paper Table 7: 89; default: 100).
    - Search bounds check: All three parameters sit on search-space bounds: `contamination` is on lower bound 0.01, `max_samples` is on lower bound 64, and `n_estimators` is on upper bound 300.
    - Test Set Evaluation (scalar metrics):
      - Accuracy: 0.48972 (paper Table 9: 0.824, $\Delta = -0.3343$; Phase 1.5 default: 0.43948, $\Delta = +0.05024$).
      - Precision: 0.14634 (paper Table 9: 0.824, $\Delta = -0.6777$; Phase 1.5 default: 0.22687, $\Delta = -0.08052$). Note: paper reported precision/recall mathematically track the benign class per Phase 1.3 finding.
      - Recall: 0.00391 (paper Table 9: 0.827, $\Delta = -0.8231$; Phase 1.5 default: 0.04951, $\Delta = -0.04560$).
      - F1-Score: 0.00760 (paper Table 9: 0.825, $\Delta = -0.8174$; Phase 1.5 default: 0.08128, $\Delta = -0.07367$).
      - ROC-AUC: 0.22893 (paper Table 9: 0.79, $\Delta = -0.5611$; Phase 1.5 default: 0.18689, $\Delta = +0.04204$).
      - MAE: 0.51028 (paper Table 9: 0.18, $\Delta = +0.3303$; Phase 1.5 default: 0.56052, $\Delta = -0.05024$).
    - Runtime: GA optimization took 364.74s (6.08 minutes); test evaluation took 0.25s.
  - Consistency checks: All passed across all three runs (`accuracy_recomputed_matches_reported`, `test_counts_match_expected`).
- **Surprise:**
  1. Section 3 Item 10 confirmed: DEAP eaSimple evaluation count per generation is 20-42, totaling 663 evals for XGBoost, 637 for IF, and 629 for SVM. This is consistent with eaSimple (which re-evaluates only changed individuals, no caching), and closely matches Table 4's sum of 616 evaluations (ranging from 20 to 38 per generation), rather than evaluating all 1,000 individuals ($50 \times 20$).
  2. Section 3 Item 7 confirmed (Fitness scale discrepancy): Table 4 shows GA fitness values ranging from avg 0.878 (min 0.853, max 0.8997) at generation 0 to avg 0.918 (min 0.9162, max 0.9183) at generation 20. Table 4's fitness scale matches neither our XGBoost (0.980-0.9955) nor our Isolation Forest (0.246-0.4947) CV accuracy. State plainly: Table 4's fitness scale (0.878 -> 0.918) also does not resemble SVM's fitness scale (generational avg 0.939 -> 0.970, best CV 0.9861). None of the three models replicate Table 4's fitness progression.
  3. Section 3 Item 9 confirmed (Isolation Forest objective mismatch & boundary pinning): Because Isolation Forest fits unsupervised without labels, tuning it to maximize supervised accuracy on balanced SMOTE data pushes all three parameters to the search-space bounds: `contamination` pinned to the minimum bound 0.01, `max_samples` pinned to 64, and `n_estimators` pinned to 300. Because the anomaly score ranking is inverted (ROC-AUC 0.23, ranking benign accounts as more anomalous than suspicious accounts), the optimal accuracy strategy is to "flag nobody" (predicting class 0 for ~99% of samples, achieving ~49% accuracy). The anomaly-to-suspicious mapping stays unchanged in Phase 1 (to be investigated in Phase 3.5).
  4. XGBoost GA gain is one test sample and sits within noise: While XGBoost test accuracy moves from 0.9967 to 0.9971, this improvement represents exactly one fewer misclassified test sample (from 10 errors [1 FP + 9 FN] in default down to 9 errors [0 FP + 9 FN] in GA, out of 3,065 test accounts). This gain of a single sample sits well within random noise.

## 2026-10-04: Phase 1.7 Comparison baselines (CART and LOF, Table 10)

- **What:** Executed `python -m src.baselines` with results in `results/phase1_7_baselines_20261004_044725.json`.
- **Why:** Replicate Table 10 baseline comparison models (Saxena et al. [14] CART, Fangfang et al. [12] LOF, Alarab et al. [16] XGBoost default) across both PSO (22 features) and Table 2 (14 features) sets under Pipeline A semantics.
- **Number:**
  - Evaluated on PSO Feature Set (22 features) vs paper Table 10:
    - CART (Saxena et al. [14]): Accuracy = 0.9935 (paper: 0.810, $\Delta = +0.1835$), Precision = 0.9928 (paper: 0.813, $\Delta = +0.1798$), Recall = 0.9941 (paper: 0.810, $\Delta = +0.1841$), F1 = 0.9935 (paper: 0.809, $\Delta = +0.1845$), ROC-AUC = 0.9935 (paper: 0.81, $\Delta = +0.1835$), MAE = 0.0065 (paper: 0.22, $\Delta = -0.2135$). Confusion matrix: `[[1519, 11], [9, 1526]]`.
    - LOF (Fangfang et al. [12]): Accuracy = 0.4349 (paper: 0.949, $\Delta = -0.5141$), Precision = 0.2909 (paper: 0.946, $\Delta = -0.6551$), Recall = 0.0893 (paper: 0.954, $\Delta = -0.8647$), F1 = 0.1366 (paper: 0.949, $\Delta = -0.8124$), ROC-AUC = 0.4012 (paper: 0.94, $\Delta = -0.5388$), MAE = 0.5651 (paper: 0.06, $\Delta = +0.5051$). Confusion matrix: `[[1196, 334], [1398, 137]]`.
    - Default XGBoost (reused from Phase 1.5, Alarab et al. [16]): Accuracy = 0.9967 (paper: 0.975, $\Delta = +0.0217$), Precision = 0.9993 (paper: 0.970, $\Delta = +0.0293$), Recall = 0.9941 (paper: 0.980, $\Delta = +0.0141$), F1 = 0.9967 (paper: 0.975, $\Delta = +0.0217$), ROC-AUC = 0.9999 (paper: 0.97, $\Delta = +0.0299$), MAE = 0.0033 (paper: 0.03, $\Delta = -0.0267$). Confusion matrix: `[[1529, 1], [9, 1526]]`.
  - Evaluated on Table 2 Reference Feature Set (14 features) vs paper Table 10:
    - CART: Accuracy = 0.9732 (paper: 0.810, $\Delta = +0.1632$), Precision = 0.9733 (paper: 0.813, $\Delta = +0.1603$), Recall = 0.9733 (paper: 0.810, $\Delta = +0.1633$), F1 = 0.9733 (paper: 0.809, $\Delta = +0.1643$), ROC-AUC = 0.9730 (paper: 0.81, $\Delta = +0.1630$), MAE = 0.0268. Confusion matrix: `[[1489, 41], [41, 1494]]`.
    - LOF: Accuracy = 0.4444 (paper: 0.949, $\Delta = -0.5046$), Precision = 0.2717 (paper: 0.946, $\Delta = -0.6743$), Recall = 0.0651 (paper: 0.954, $\Delta = -0.8889$), F1 = 0.1051 (paper: 0.949, $\Delta = -0.8439$), ROC-AUC = 0.3813 (paper: 0.94, $\Delta = -0.5587$), MAE = 0.5556. Confusion matrix: `[[1262, 268], [1435, 100]]`.
    - Default XGBoost (reused from Phase 1.5): Accuracy = 0.9896 (paper: 0.975, $\Delta = +0.0146$), Precision = 0.9883, Recall = 0.9909, F1 = 0.9896, ROC-AUC = 0.9992, MAE = 0.0104. Confusion matrix: `[[1512, 18], [14, 1521]]`.
  - Wall-clock runtime: PSO set: CART 0.070s, LOF 2.100s. Table 2 set: CART 0.046s, LOF 1.341s. Total script runtime: 3.82s.
  - Consistency checks: All passed (`class_totals_consistent_across_models`, `accuracy_recomputed_matches_reported`, `test_counts_match_expected`).
- **Surprise:**
  1. Supervised tree models exploit SMOTE leakage: CART achieves 0.9935 accuracy on our 22 PSO features and 0.9732 on Table 2's 14 features, vastly outperforming Saxena et al. reported 0.810. Standard decision trees easily separate the feature space when SMOTE interpolation occurs before splitting.
  2. Unsupervised LOF fails completely on balanced test data: LOF achieves only 0.4349 accuracy (AUC 0.4012), mirroring Isolation Forest's failure (0.4395). LOF AUC (0.40 and 0.38) is below 0.5 like Isolation Forest's, so both unsupervised detectors rank suspicious accounts below benign ones. Like IF, unsupervised density methods cannot reliably flag SMOTE-synthesized accounts as outliers without supervised threshold adjustment. Fangfang et al.'s reported 0.949 accuracy is completely irreproducible under Pipeline A semantics.
  3. Table 10 MAE arithmetic contradictions: Paper Table 10 reports CART Accuracy 0.810 and MAE 0.22 (whereas $1 - 0.810 = 0.190$, a discrepancy of 0.030); LOF reports Accuracy 0.949 and MAE 0.06 (whereas $1 - 0.949 = 0.051$, a discrepancy of 0.009).
  4. Alarab et al. XGBoost identity confirmed: The XGBoost numbers reported in Table 10 (Acc 0.975, Prec 0.970, Rec 0.980, F1 0.975, AUC 0.97) are identical to the paper's own default XGBoost baseline in Table 8.

## 2026-10-04: Phase 1.8 Master benchmark table and Phase 1 closing audit

- **What:** Aggregated all Phase 1 results into master benchmark artifacts: `results/phase1_8_benchmark_20261004_044733.json`, `.csv`, and `.md`.
- **Why:** Provide a unified reproduction benchmark comparing published values against Pipeline A, run cross-model consistency checks across all test evaluations, and audit all 13 paper inconsistencies from PLAN.md Section 3 to conclude Phase 1.
- **Number:**
  - Master Benchmark Summary (Pipeline A PSO vs Paper):
    - XGBoost (Default): Paper Acc 0.975 -> Pipeline A 0.9967 ($\Delta +0.0217$); Paper F1 0.975 -> Pipeline A 0.9967 ($\Delta +0.0217$); Paper AUC 0.970 -> Pipeline A 0.9999 ($\Delta +0.0299$).
    - XGBoost (GA Tuned): Paper Acc 0.992 -> Pipeline A 0.9971 ($\Delta +0.0051$); Paper F1 0.992 -> Pipeline A 0.9971 ($\Delta +0.0051$); Paper AUC 0.990 -> Pipeline A 0.9999 ($\Delta +0.0099$).
    - SVM (Default): Paper Acc 0.744 -> Pipeline A 0.9377 ($\Delta +0.1937$); Paper F1 0.765 -> Pipeline A 0.9385 ($\Delta +0.1735$); Paper AUC 0.710 -> Pipeline A 0.9698 ($\Delta +0.2598$).
    - SVM (GA Tuned): Paper Acc 0.870 -> Pipeline A 0.9883 ($\Delta +0.1183$); Paper F1 0.870 -> Pipeline A 0.9883 ($\Delta +0.1183$); Paper AUC 0.860 -> Pipeline A 0.9980 ($\Delta +0.1380$).
    - Isolation Forest (Default): Paper Acc 0.694 -> Pipeline A 0.4395 ($\Delta -0.2545$); Paper F1 0.707 -> Pipeline A 0.0813 ($\Delta -0.6257$); Paper AUC 0.530 -> Pipeline A 0.1869 ($\Delta -0.3431$).
    - Isolation Forest (GA Tuned): Paper Acc 0.824 -> Pipeline A 0.4897 ($\Delta -0.3343$); Paper F1 0.825 -> Pipeline A 0.0076 ($\Delta -0.8174$); Paper AUC 0.790 -> Pipeline A 0.2289 ($\Delta -0.5611$).
    - CART (Baseline): Paper Acc 0.810 -> Pipeline A 0.9935 ($\Delta +0.1835$); Paper F1 0.809 -> Pipeline A 0.9935 ($\Delta +0.1845$); Paper AUC 0.810 -> Pipeline A 0.9935 ($\Delta +0.1835$).
    - LOF (Baseline): Paper Acc 0.949 -> Pipeline A 0.4349 ($\Delta -0.5141$); Paper F1 0.949 -> Pipeline A 0.1366 ($\Delta -0.8124$); Paper AUC 0.940 -> Pipeline A 0.4012 ($\Delta -0.5388$).
    - XGBoost (Table 10 Baseline): Paper Acc 0.975 -> Pipeline A 0.9967 ($\Delta +0.0217$); Paper F1 0.975 -> Pipeline A 0.9967 ($\Delta +0.0217$); Paper AUC 0.970 -> Pipeline A 0.9999 ($\Delta +0.0299$).
  - Future columns: `Pipeline B = "not yet run"` and `Optimised = "not yet run"` across all 9 rows.
  - Test set diagnostics: 3,065 test rows (1,530 benign, 1,535 suspicious); 1,245 synthetic accounts (40.62% contamination); always-benign baseline accuracy = 0.49918.
  - Cross-model consistency checks: Passed across all 13 test evaluations without discrepancy.
- **Audit of PLAN.md Section 3 Paper Inconsistencies (Phase 1 Status):**
  1. **SMOTE contradiction** (Section 5 says SMOTE on training folds only, but counts 15,324 and 12,259/3,065 split imply SMOTE before split): **reproducible: counts match exactly with SMOTE before the split (consistent with item 1); the authors' protocol is an inference; needs Pipeline B (Phase 2.0)**. Contaminates test set with 1,245 synthetic accounts (40.62%).
  2. **Leakage order** (Scaling, PSO on whole dataset, and SMOTE all precede split): **CONFIRMED** in Phase 1.2, 1.4, 1.5. Paper Algorithm 6 explicitly places split as Step 4 after feature selection and SMOTE. **Needs Pipeline B (Phase 2.0)** for leakage-safe execution.
  3. **Cleaning removes mostly suspicious accounts** (2,178 -> 1,328 suspicious vs 7,663 -> 7,662 benign): **CONFIRMED** in Phase 1.1 and 1.2. Dropping numeric NaNs drops 829 suspicious and 0 benign accounts. Missingness is 100% label-linked in numeric ERC20 features.
  4. **Class counts differ** between 4.1 (7,663/2,178) and 4.2.4 (7,662/1,328): **CONFIRMED** in Phase 1.1 and 1.2. 7,662/1,328 is post-cleaning. Raw CSV is 7,662/2,179; post-cleaning is 7,662/1,350 (unexplained 22-row gap).
  5. **Confusion-matrix labels** (TP+FN sum fluctuations across models): **explained (inference)** in Phase 1.3. Test set was fixed (1,544 benign, 1,521 suspicious per row sums TP+FP=1544, TN+FN=1521). Discrepancy is explained by the layout `[[TN, FP], [FN, TP]]` being interpreted as `[[TP, FP], [FN, TN]]`. Reported Precision and Recall are consistent with the 1,544-sample class.
  6. **Figures 13/14 text swapped** (IF before/after GA descriptions): I checked the paper. Figure 13's caption says IF before GA, but the text calls it "after GA" (1130/997/414/524); Figure 14's caption says after GA, but the text calls it "before GA" (1273/1254/271/267). [El-Attar et al., 2025, Figures 13–14]
  7. **Fitness metrics unclear** (PSO RMSE 0.3443 vs GA fitness 0.878->0.918 in Table 4, typos in Table 4): **CONFIRMED** in Phase 1.4 and 1.6. PSO RMSE 0.3443 corresponds to ~88% accuracy; our PSO reached RMSE 0.0976 (~99% accuracy). GA Table 4 fitness scale (0.878->0.918) matches none of XGBoost (0.995), IF (0.49), or SVM (0.986). Table 4 Gen 6 min (0.982 > avg 0.898) and Gen 13 std (0.1524) confirmed as printed typos.
  8. **Feature count:** CSV has 51 columns; Table A2 lists 48 rows (Index, Address, Flag + 45 features); text says 49; the CSV has 47 candidate features plus Unnamed: 0, Index, Address, FLAG.
  9. **IF is unsupervised but tuned with supervised accuracy**: **CONFIRMED** in Phase 1.6. Tuning unsupervised IF to maximize supervised accuracy pushes all hyperparameters to search bounds (contamination=0.01, max_samples=64, n_estimators=300), effectively predicting "all benign" to achieve ~49% accuracy on balanced data.
  10. **GA budget** (Text says 1,000 evals; Table 4 shows 616 evals): **explained in Phase 1.6**. Table 4 sums to 616; our runs are 663 (XGBoost), 637 (Isolation Forest), and 629 (SVM). This is consistent with `eaSimple`, not an exact match.
  11. **Table 10 baselines** (Match paper's default XGBoost [0.975]; std of accuracy 0.109 unexplained): **CONFIRMED** in Phase 1.7 and 1.8. Table 10 Alarab et al. XGBoost metrics match Table 8 XGBoost default exactly. Standard deviation of accuracy column remains unexplained in paper text.
  12. **"50 million transactions" vs 9,841 account-level rows**: **Consistent with account-level aggregates; the paper's 50 million transactions cannot be checked from the CSV alone.**
  13. **Unspecified hyperparameters and procedures**: **CONFIRMED & AUDITED** in `docs/ASSUMPTIONS.md`. All unspecified items (PSO swarm size, coefficients, SEG, discretization threshold, fitness model; GA rates, parent count, CV folds, search bounds; SMOTE k_neighbors; SVM kernel; XGBoost subsample; token frequency encoding; random seed) logged with values and rationale.
- **Unreproduced Items Summary:**
  1. **LOF Accuracy (Table 10)**: 0.4349 vs paper reported 0.949 ($\Delta = -0.5141$).
  2. **Isolation Forest Accuracy (Tables 8 & 9)**: Default 0.4395 vs 0.694 ($\Delta = -0.2545$); GA 0.4897 vs 0.824 ($\Delta = -0.3343$).
  3. **Table 4 GA Fitness Scale**: 0.878 -> 0.918 matches none of the models (XGBoost 0.995, SVM 0.986, IF 0.49).
  4. **Post-Cleaning Suspicious Count**: Dropping all numeric NaNs yields 1,350 suspicious accounts remaining (829 dropped) vs paper reported 1,328 (851 dropped), leaving an unexplained 22-row gap.
  5. **Table 10 Arithmetic**: CART MAE reported 0.22 vs $1 - 0.810 = 0.190$; LOF MAE reported 0.06 vs $1 - 0.949 = 0.051$.
- **Known minor deviations (deferred):**
  - Hardcoded literals in `src/ga.py` (probe budget 4x1, 30-minute threshold).
  - Hardcoded literal in `src/evaluate.py` (accuracy tolerance 1e-3).
  - Hardcoded literal in `src/benchmark.py` (expected_n_test 3065).
  - Hardcoded literals in `src/pso.py` (paper_reported_rmse, paper_feature_count in the summary payload).
  - To move to config when those files are next touched.

## 2026-10-04: Phase 2.0b Leakage ladder rungs L1 and B (default models and baselines)

- **What:** Executed `python -m src.pipeline_b` evaluating default XGBoost, SVM, Isolation Forest, CART, and LOF on ladder rungs L1 ("SMOTE after split only") and B (full leakage-safe: stratified split first, TokenFrequencyEncoder and scaler fit on train only, PSO with fold-wise SMOTE on train only, test set natural). Output saved to `results/phase2_0b_pipeline_b_ladder_20261004_161846.json`.
- **Why:** Evaluate the impact of SMOTE leakage and preprocessing leakage by isolating them across ladder rungs L1 and B on natural test distributions, establishing rigorous leakage-free baselines for all models before GA tuning.
- **Number:**
  - Test set: 1,803 samples (1,533 benign, 270 suspicious; 0 synthetic rows, 0.00% contamination). Matches cleaned natural class ratio within 1 sample (expected 270.09 vs actual 270).
  - Majority baseline: Always-benign accuracy = 0.8502 (85.02%), suspicious recall = 0.0000.
  - Rung L1 Performance (SMOTE after split only; leaky TokenFrequencyEncoder & scaling):
    - XGBoost: Accuracy = 0.9945, Precision = 0.9745, Recall = 0.9889 (267/270), F1 = 0.9816, ROC-AUC = 0.9998, PR-AUC = 0.9988, MCC = 0.9784.
    - SVM: Accuracy = 0.9218, Precision = 0.6667, Recall = 0.9556 (258/270), F1 = 0.7854, ROC-AUC = 0.9530, PR-AUC = 0.6153, MCC = 0.7573.
    - Isolation Forest: Accuracy = 0.7349, Precision = 0.0517, Recall = 0.0444 (12/270), F1 = 0.0478, ROC-AUC = 0.1499, PR-AUC = 0.0904, MCC = -0.1056.
    - CART: Accuracy = 0.9806, Precision = 0.9038, Recall = 0.9741 (263/270), F1 = 0.9376, ROC-AUC = 0.9779, PR-AUC = 0.8842, MCC = 0.9270.
    - LOF: Accuracy = 0.6916, Precision = 0.1478, Recall = 0.2222 (60/270), F1 = 0.1775, ROC-AUC = 0.5411, PR-AUC = 0.1742, MCC = -0.0030.
  - Rung B Performance (Full leakage-safe):
    - XGBoost: Accuracy = 0.9945, Precision = 0.9815, Recall = 0.9815 (265/270), F1 = 0.9815, ROC-AUC = 0.9997, PR-AUC = 0.9986, MCC = 0.9782.
    - SVM: Accuracy = 0.9196, Precision = 0.6607, Recall = 0.9519 (257/270), F1 = 0.7800, ROC-AUC = 0.9523, PR-AUC = 0.6112, MCC = 0.7510.
    - Isolation Forest: Accuracy = 0.7399, Precision = 0.0538, Recall = 0.0444 (12/270), F1 = 0.0487, ROC-AUC = 0.1356, PR-AUC = 0.0894, MCC = -0.1010.
    - CART: Accuracy = 0.9828, Precision = 0.9193, Recall = 0.9704 (262/270), F1 = 0.9441, ROC-AUC = 0.9777, PR-AUC = 0.8965, MCC = 0.9345.
    - LOF: Accuracy = 0.7022, Precision = 0.1550, Recall = 0.2222 (60/270), F1 = 0.1826, ROC-AUC = 0.5501, PR-AUC = 0.1831, MCC = +0.0077.
  - PSO feature selection on train split (Rung B): selected 22 features, best RMSE = 0.0886 (cached to `results/cache/pso_pipeline_b.json`).
- **Surprise:**
  1. XGBoost performance delta between Pipeline A (0.9967) and Rung B (0.9945) corresponds to just 2 additional errors in the natural test set of 1,803 samples; that the difference is within noise cannot be excluded.
  2. Tree models (XGBoost F1 0.9815, CART F1 0.9441) generalize well to natural test data without synthetic balance, far exceeding the 85.02% majority baseline.
  3. Unsupervised methods perform poorly on natural class ratios: Isolation Forest test accuracy (0.7399) is below the 85.02% majority baseline; its ROC-AUC (0.1356) below 0.5 indicates inverted ranking of anomaly scores. LOF accuracy (0.7022) is also well below majority baseline (ROC-AUC 0.5501).

## 2026-10-04: Phase 2.0c Duplicate and train/test leakage diagnostic

- **What:** Executed `python -m src.diagnostics --duplicates` auditing the unscaled 47-feature cleaned matrix; output saved to `results/phase2_0c_duplicates_20261004_163639.json`.
- **Why:** Investigate whether duplicate feature rows or train/test feature overlap explain model performance, and evaluate whether default XGBoost retains high performance on strictly unseen test accounts.
- **Number:**
  - Duplicate rows overall (`keep='first'`): 266 redundant rows (2.95% of 9,012 cleaned accounts), comprising 23 benign and 243 suspicious accounts.
  - Duplicate cluster rows (`keep=False`): 292 rows (3.24%), comprising 44 benign and 248 suspicious accounts.
  - Contradictory groups (identical feature vector, different label): Exactly 0 groups (0 rows).
  - Train/test overlap: Exactly 57 test rows (3.16% of 1,803 test samples) have an identical feature vector in the training split (9 benign, 48 suspicious).
  - Strictly unseen test accounts: 1,746 accounts (96.84% of test set), consisting of 1,524 benign and 222 suspicious accounts.
  - Majority baseline on unseen subset: 0.8729 (87.29%).
  - XGBoost performance on unseen test rows: Accuracy = 0.9943 (vs 0.9945 full, $\Delta = -0.0002$), Precision = 0.9775 (vs 0.9815 full, $\Delta = -0.0040$), Recall = 0.9775 (vs 0.9815 full, $\Delta = -0.0040$), F1 = 0.9775 (vs 0.9815 full, $\Delta = -0.0040$), ROC-AUC = 0.9997 (vs 0.9997 full, $\Delta = -0.00006$), PR-AUC = 0.9980 (vs 0.9986 full, $\Delta = -0.0006$), MCC = 0.9742 (vs 0.9782 full, $\Delta = -0.0040$). Confusion matrix: `[[1519, 5], [5, 217]]` (10 errors total across 1,746 unseen accounts).
- **Surprise:**
  1. Complete absence of label contradictions: Exactly 0 contradictory groups exist among all duplicate feature vectors in the dataset.
  2. High test performance is not driven by train/test duplicate overlap: Filtering out the 57 overlapping samples leaves XGBoost accuracy virtually unchanged (0.9943 on 1,746 unseen accounts vs 0.9945 on the full test set; that the delta of -0.0002 is within noise cannot be excluded).

## 2026-10-04: Phase 2.0c Genetic Algorithm hyperparameter tuning (Rungs L1 and B)

- **What:** Executed GA hyperparameter optimization across ladder rungs: XGBoost Rung B (`results/phase2_0c_ga_b_xgboost_20261004_164208.json`), XGBoost Rung L1 (`results/phase2_0c_ga_l1_xgboost_20261004_164511.json`), Isolation Forest Rung B (`results/phase2_0c_ga_b_isolation_forest_20261004_165411.json`), and SVM Rung B (`results/phase2_0c_ga_b_svm_20261004_171516.json`).
- **Why:** Evaluate GA hyperparameter optimization under leakage-safe conditions (Rung B: inner 3-fold CV with fold-wise SMOTE, optimizing `f1_suspicious`) vs Rung L1 (pre-CV SMOTE), and examine tuning estimates vs test set generalization.
- **Number:**
  - XGBoost Rung B GA:
    - 663 evals, 319.90s (5.33 min).
    - Best inner-CV fitness (`f1_suspicious`): 0.9710.
    - Test metrics: Accuracy = 0.9911, Precision = 0.9635, Recall = 0.9778 (264/270), F1 = 0.9706, ROC-AUC = 0.9997, PR-AUC = 0.9986, MCC = 0.9654.
    - Tuning delta (Test F1 - CV F1): $0.9706 - 0.9710 = -0.0004$.
    - Best parameters: `n_estimators: 300`, `gamma: 0.0`, `min_child_weight: 5.1844`, `colsample_bytree: 0.7517`, `max_depth: 7`, `reg_lambda: 8.9637`, `learning_rate: 0.8657`. Search-space bounds: `n_estimators` pinned to upper bound 300, `gamma` pinned to lower bound 0.0.
  - XGBoost Rung L1 GA:
    - 663 evals, 172.53s (2.88 min).
    - Best inner-CV fitness (`f1_suspicious`): 0.9951.
    - Test metrics: Accuracy = 0.9928, Precision = 0.9639, Recall = 0.9889 (267/270), F1 = 0.9762, ROC-AUC = 0.9998, PR-AUC = 0.9991, MCC = 0.9721.
    - Tuning delta (Test F1 - CV F1): $0.9762 - 0.9951 = -0.0189$.
    - Best parameters: `n_estimators: 103`, `gamma: 0.0`, `min_child_weight: 1.0`, `colsample_bytree: 0.6383`, `max_depth: 6`, `reg_lambda: 5.1412`, `learning_rate: 0.8942`. Search-space bounds: `min_child_weight` (1.0) and `gamma` (0.0) pinned to lower bounds.
  - SVM Rung B GA:
    - 629 evals, 1253.88s (20.90 min).
    - Best inner-CV fitness (`f1_suspicious`): 0.9243.
    - Test metrics: Accuracy = 0.9795 (vs default 0.9196, $\Delta = +0.0599$), Precision = 0.8896 (vs default 0.6607, $\Delta = +0.2289$), Recall = 0.9852 (266/270; vs default 0.9519, $\Delta = +0.0333$), F1 = 0.9350 (vs default 0.7800, $\Delta = +0.1550$), ROC-AUC = 0.9983 (vs default 0.9523, $\Delta = +0.0460$), PR-AUC = 0.9904 (vs default 0.6112, $\Delta = +0.3792$), MCC = 0.9245 (vs default 0.7510, $\Delta = +0.1735$).
    - Tuning delta (Test F1 - CV F1): $0.9350 - 0.9243 = +0.0107$.
    - Best parameters: `C: 76.6149`, `gamma: 5.0378`.
  - Isolation Forest Rung B GA:
    - 637 evals, 531.72s (8.86 min).
    - Best inner-CV fitness (`f1_suspicious`): 0.1314.
    - Test metrics: Accuracy = 0.3172 (vs default 0.7399), Precision = 0.0620, Recall = 0.2519 (68/270; vs default 0.0444), F1 = 0.0995, ROC-AUC = 0.1957, PR-AUC = 0.0920, MCC = -0.3066.
    - Tuning delta (Test F1 - CV F1): $0.0995 - 0.1314 = -0.0319$.
    - Best parameters: `contamination: 0.4979`, `max_samples: 64`, `n_estimators: 145`. Search-space bounds: `contamination` pinned to search ceiling 0.4979, `max_samples` pinned to lower bound 64.
- **Surprise:**
  1. Optimistic tuning estimate in L1 vs faithful estimate in B: In Rung L1, pre-CV SMOTE creates an optimistic tuning estimate where inner-CV F1 reaches 0.9951 while test F1 is 0.9762 ($\Delta = -0.0189$). In Rung B, fold-wise SMOTE produces an estimate matching test generalization: inner-CV F1 is 0.9710 while test F1 is 0.9706 ($\Delta = -0.0004$).
  2. XGBoost parameter bounds: In Rung B, `n_estimators` reaches the upper bound (300) and `gamma` sits at the lower bound (0.0). In Rung L1, `min_child_weight` (1.0) and `gamma` (0.0) sit at lower bounds.
  3. Large SVM GA gain: GA tuning yields substantial gains for SVM, lifting test accuracy from 0.9196 to 0.9795, F1 from 0.7800 to 0.9350, and PR-AUC from 0.6112 to 0.9904, correctly identifying 266 of 270 suspicious accounts with 33 false positives.
  4. Isolation Forest contamination pinned to ceiling: Optimizing unsupervised IF for `f1_suspicious` pushes contamination to the search ceiling (0.4979). Because ROC-AUC (0.1957) is below 0.5, indicating an inverted ranking of anomaly scores relative to suspicious labels, predicting more anomalies flags 1,029 false positives and causes test accuracy to drop to 0.3172 (far below the 0.8502 baseline).

## 2026-11-30: Phase 1.9 Paper-alignment reruns (5-fold GA, paper's parameters, Table 2 GA, token proxy)

- **What:** Reran every GA with stratified 5-fold CV for fitness (Pipeline A on PSO and Table 2 features, rung L1, rung B), evaluated the paper's published tuned hyperparameters, and measured the token label-proxy column. Changes and reasons: `docs/PIPELINE_A_PLAN.md`. Results:
  - Pipeline A defaults: `results/phase1_5_pipeline_a_defaults_20261130_153528.json`
  - Pipeline A GA, PSO features: `results/phase1_6_ga_{xgboost,svm,isolation_forest}_pso_20261130_*.json`
  - Pipeline A GA, Table 2 features: `results/phase1_6_ga_{xgboost,svm,isolation_forest}_table2_20261130_*.json`
  - Paper's parameters: `results/phase1_9_paper_params_20261130_181020.json`
  - Baselines: `results/phase1_7_baselines_20261130_181022.json`
  - Benchmark: `results/phase1_8_benchmark_20261130_181023.{json,csv,md}`
  - Ladder: `results/phase2_0b_pipeline_b_ladder_20261130_181027.json`, `results/phase2_0c_ga_{l1_xgboost,b_xgboost,b_svm,b_isolation_forest}_20261130_*.json`, `results/phase2_0d_ladder_benchmark_20261130_191432.{json,csv,md}`
  - Token proxy: `results/phase1_9_token_proxy_20261130_191431.json`
- **Why:** Paper Section 5 gives "stratified 5-fold cross-validation", the only fold count in the paper; we had used 3. Testing the paper's own hyperparameters separates pipeline differences from GA-search differences. The token column needed measuring because PSO selected it and it behaves as a label proxy.
- **Number:**
  - Unchanged (checked against the previous run): PSO caches (hashes match, PSO not rerun), Pipeline A split 1,530 / 1,535, default XGBoost matrix `[[1529, 1], [9, 1526]]`, all default, CART and LOF metrics on A, L1 and B. All consistency checks passed; 126 tests pass, 1 skipped.
  - 5-fold vs previous 3-fold GA (test accuracy; F1 for L1/B):

    | Model | Rung | 3-fold | 5-fold | Best params (5-fold) |
    |---|---|---|---|---|
    | XGBoost | A (PSO) | 0.9971 | 0.9971 | n_estimators 300, max_depth 9, lr 0.256, colsample 0.717, reg_lambda 3.04 |
    | SVM | A (PSO) | 0.9883 | 0.9886 | C 100 (upper bound), gamma 10.10 |
    | Isolation Forest | A (PSO) | 0.4897 | 0.4891 | contamination 0.01 (lower bound), max_samples 64, n_estimators 177 |
    | XGBoost | L1 (F1) | 0.9762 | 0.9835 | n_estimators 130, max_depth 6, lr 0.207 |
    | XGBoost | B (F1) | 0.9706 | 0.9834 | n_estimators 183, max_depth 10, lr 0.589 |
    | SVM | B (F1) | 0.9350 | 0.9252 | C 43.66, gamma 0.769 |
    | Isolation Forest | B (F1) | 0.0995 | 0.0980 | contamination 0.497 (near ceiling), max_samples 64 |

    XGBoost on A has the same accuracy but a different matrix (3 FP, 6 FN; previously 0 FP, 9 FN). Every move on A is under 0.001, i.e. 1-2 test rows. On B, XGBoost F1 rises 0.0128 and SVM F1 falls 0.0098 (accuracy 0.9795 -> 0.9762). The paper's ranking XGBoost > SVM > IF still holds on every rung.
  - GA on Table 2 features (Pipeline A): XGBoost 0.9912, SVM 0.9651 (C 100, gamma 20, both upper bounds), IF 0.4894. The ranking holds here too.
  - Paper's tuned hyperparameters (Tables 5-7) trained on our data:

    | Model | Paper (Table 9) | PSO features | Table 2 features | Our GA (PSO) |
    |---|---|---|---|---|
    | XGBoost | 0.992 | 0.9954 | 0.9889 | 0.9971 |
    | SVM | 0.87 | 0.9883 | 0.9067 | 0.9886 |
    | Isolation Forest | 0.824 | 0.3560 | 0.3533 | 0.4891 |

    The paper's SVM parameters score the same as our GA's on PSO features (0.9883 vs 0.9886), so the gap to the paper's 0.87 does not come from GA search. The paper's IF parameters (contamination 0.3) score worse than the default.
  - L1 vs B tuning estimate: L1 inner-CV F1 0.9954 vs test 0.9835 (-0.0119, optimistic, as before); B inner-CV 0.9766 vs test 0.9834 (+0.0067; slightly pessimistic now, previously -0.0004).
  - Token proxy (Pipeline A cleaned data): `erc20_most_sent_token_type` is blank for 1,191 suspicious and 0 benign rows, `0` for 0 suspicious and 4,399 benign, `None` or empty for 0 suspicious and 1,868 benign. The single rule "blank means suspicious" reaches accuracy 0.9824 / F1 0.9374 on A's cleaned data and 0.9895 / F1 0.9635 on B's test set, above default SVM on B (F1 0.7800).
  - Token impact on default models:

    | Variant | A XGBoost acc | A SVM acc | B XGBoost F1 | B SVM F1 | B CART F1 |
    |---|---|---|---|---|---|
    | current PSO features (A 22, B 22) | 0.9967 | 0.9377 | 0.9815 | 0.7800 | 0.9441 |
    | minus the proxy column (21) | 0.9876 | 0.7057 | 0.9481 | 0.4511 | 0.8728 |
    | PSO rerun without both token columns (A 23, B 26) | 0.9915 | 0.6728 | 0.9478 | 0.3983 | 0.9025 |

    PSO's best RMSE without token columns: A 0.1672 (with: 0.0976), B 0.1780 (with: 0.1033). Paper: 0.3443.
- **Surprise:**
  1. The paper's cleaning count is explained. `ERC20_most_rec_token_type` has exactly 851 empty cells, and exactly 25 columns contain empty cells, matching Section 4.2.1's "851 instances of missing data across 25 features"; 9,841 - 851 = 8,990. Dropping them leaves 7,640 benign / 1,350 suspicious, while Section 4.2.4 says 7,662 / 1,328. The 22 rows are benign, not suspicious; 1,328 looks like 8,990 - 7,662 (inference). Sections 4.2.4-4.2.5 (15,324, 12,259 / 3,065) need all 7,662 benign rows, so the paper's numbers cannot all hold on one dataset. We keep 9,012 rows as a deliberate deviation.
  2. Our earlier NaN counts were wrong. pandas parses the real token name `None` as missing: the 2,697 / 871 NaNs are 841 empty + 1,856 `None` and 851 empty + 20 `None`. Literal empties touch 860 rows (31 benign, 829 suspicious), not 2,720 (1,891 benign). The Phase 1.1 and 1.2 entries carry correction notes.
  3. The token column is a label proxy. XGBoost barely notices its removal (A -0.0091 accuracy, B -0.0334 F1), but default SVM loses 0.23 accuracy on A and 0.33 F1 on B. Pipeline B also selected it, so B's SVM and CART baselines are inflated by it. Removing the token columns also moves PSO's RMSE towards the paper's 0.3443, so the paper's PSO may not have had this proxy.
  4. Isolation Forest does not fit the paper's numbers under any setting we tried. At contamination 0.1 and 0.3 a random split should flag about 10% and 30% of test rows (ours flags 10.9% at default), yet the paper's IF matrices split about 46/54 and 50/50 across predicted classes. Recorded, not tuned towards.
  5. Paper-orientation precision/recall (Eq. 13-14 applied to Tables 8-9) is now reported beside the suspicious-class reading in `phase1_8_benchmark`. For Table 10 rows (CART, LOF) applying the paper orientation is an assumption: those numbers come from other papers.

## 2026-12-01: Phase 2.1 Profile of Pipeline B

- **What:** Ran `python -m src.profiling` (reduced GA budget: population 10, 2 generations, 5-fold, per-evaluation timing). Results: `results/phase2_1_profile_20261130_202132.json` and `results/phase2_1_profile_20261130_202132.md`. Plan: `docs/PHASE2_1_PLAN.md`.
- **Why:** PLAN 2.1. Phase 2.2 speed-ups must be ranked by measured share and Phase 2.5 must report a speed-up against a baseline. The paper reports no runtimes (PLAN Section 3 item 11), so there is no paper number to compare with.
- **Number:** (8-core Apple Silicon Mac, Python 3.14.10, scikit-learn 1.9.1, XGBoost 3.4.1; one run)
  - Full Pipeline B run: **51.7 min**. Sources: GA rows are the measured 2026-11-30 full runs; the rest is from this profile.

    | Stage | Time | Share |
    |---|---:|---:|
    | GA SVM | 30.5 min | 59.1% |
    | GA Isolation Forest | 12.0 min | 23.3% |
    | GA XGBoost | 7.3 min | 14.2% |
    | PSO (uncached; 1,530 evaluations, 69 ms each) | 1.8 min | 3.4% |
    | Five default models | 2.2 s | 0.1% |
    | Data stages, load to SMOTE | 71 ms | 0.0% |

  - Inside one GA evaluation (5 folds), share of time:

    | Model | Mean / eval | SMOTE | Fit | Predict | Other |
    |---|---:|---:|---:|---:|---:|
    | XGBoost | 1.15 s | 3.1% | 94.4% | 1.5% | 1.0% |
    | Isolation Forest | 1.56 s | 2.9% | 84.5% | 11.8% | 0.9% |
    | SVM | 7.13 s | 0.6% | 70.2% | 28.9% | 0.3% |

  - Slowest SVM evaluations: C and gamma both near 0.01 (13-22 s each). The GA's final choice (C 43.7, gamma 0.77) fits the full 12,258-row training set in 0.37 s; default C 0.1, gamma 0.1 takes 1.11 s.
  - SVM fit time vs rows (default params): 3,064 rows 0.09 s, 6,129 rows 0.33 s, 12,258 rows 1.11 s. Doubling the rows multiplies fit time by about 3.4-3.5.
  - Duplicate evaluations in the reduced runs: XGBoost 0 of 26, Isolation Forest 4 of 22, SVM 1 of 18. The SVM duplicate was the slowest setting (22.5 s and 13.7 s).
  - XGBoost reports `tree_method = auto` and `n_jobs = None` (all cores).
  - Checks: uncached PSO selected the same 22 features as `results/cache/pso_pipeline_b.json`. All 14 cache files were byte-for-byte unchanged after the profile. 139 tests pass, 1 skipped.
  - Without the token columns (26 features), default SVM fit takes 2.9 s instead of 1.2 s; the other default models change little.
- **Surprise:**
  1. **SMOTE repetition is not a cost.** Pipeline B reruns SMOTE on the same 5 folds for every evaluation, but it takes only 0.6-3.1% of GA time. Caching it, which the plan expected to matter, is low priority.
  2. **GA time is almost all model fitting, and SVM is most of it.** SVM GA alone is 59% of Pipeline B. Its cost sits in the low-C, low-gamma corner of the search space, which GA leaves early, so short GA runs overstate it: the reduced run extrapolates to 74.7 min against the measured 30.5 min.
  3. **SVM prediction is expensive.** 29% of SVM evaluation time is predicting the validation fold, because slow settings keep thousands of support vectors.
  4. **"Switch XGBoost to hist" (PLAN 2.2) gains nothing.** XGBoost 3.4 reports `auto`, which in XGBoost 2.0 and later selects `hist`.
  5. **CPU-to-wall ratio is not a measure of useful parallelism here.** Isolation Forest shows about 5 cores busy with DataFrame input, but runs in the same wall time as with a NumPy array (1 core). The extra CPU is overhead. SVM shows 1.8 and is effectively single-core, so running GA evaluations in parallel is the largest available speed-up.
  6. **Extrapolating from a reduced GA is unreliable** (XGBoost 12.7 vs 7.3 min measured, Isolation Forest 16.5 vs 12.0, SVM 74.7 vs 30.5). Phase 2.5 must compare full runs.

## 2026-12-01: Phase 2.2 Faster GA with identical results

- **What:** GA now evaluates each generation as one batch: in parallel worker processes (`ga.n_workers: 0`, one per core, XGBoost one thread per worker), reusing the fitness of hyperparameter sets already evaluated (`ga.reuse_duplicates: true`), with Pipeline B's fold-wise SMOTE done once per fold. Checked with `python -m src.speed_check` at the paper's full budget against the 2026-11-30 serial runs. Results: `results/phase2_2_speed_check_20261130_214336.{json,md}`. Plan: `docs/PHASE2_2_PLAN.md`.
- **Why:** PLAN 2.2. Phase 2.1 measured GA at 97% of Pipeline B's time, with SVM evaluations effectively on one core. The paper fixes the GA budget (population 50, 20 generations, roulette; Section 4.3) and stratified 5-fold CV (Section 5); none of these changed.
- **Number:** (Apple M2: 4 performance + 4 efficiency cores; 8 workers; nothing else running)

  | Pipeline | Model | Before (serial) | After | Speed-up | Evaluations (unique) | Same result |
  |---|---|---:|---:|---:|---:|---|
  | B | XGBoost | 7.3 min | 1.1 min | 6.7x | 663 (629) | yes |
  | B | Isolation Forest | 12.0 min | 3.5 min | 3.4x | 637 (576) | yes |
  | B | SVM | 30.5 min | 9.0 min | 3.4x | 629 (543) | yes |
  | A | XGBoost | 4.3 min | 1.3 min | 3.4x | 663 (632) | yes |
  | A | Isolation Forest | 7.3 min | 4.5 min | 1.6x | 637 (571) | yes |
  | A | SVM | 40.7 min | 16.2 min | 2.5x | 629 (531) | yes |
  | | **All six GA runs** | **102.2 min** | **35.6 min** | **2.9x** | | |

  - "Same result" means identical best hyperparameters, best CV fitness, evaluation count, test confusion matrix and test metrics (tolerance 1e-12). All six runs were identical; so were all six in an earlier run disturbed by the test suite running alongside.
  - Duplicate reuse skipped 5-16% of evaluations (SVM: 86 of 629 on B, 98 of 629 on A).
  - Fold-wise SMOTE once per fold: 0.02-0.05 s per GA run in B, instead of about 3,150 SMOTE runs.
  - Pipeline B total: about 52 min before (Phase 2.1), about 16 min of GA plus about 2 min of PSO and data after.
  - Worker count on B: Isolation Forest 3.0 / 2.9 / 3.5 min with 4 / 6 / 8 workers; SVM 11.8 / 9.0 min with 6 / 8 workers. All identical results. 8 workers (all cores) is kept.
- **Surprise:**
  1. **Running XGBoost on one thread per worker gave bit-identical results.** This was the main risk in the plan; it did not occur on any of the six runs.
  2. **The speed-up is below the 3-6x estimate for SVM and Isolation Forest.** The M2 has 4 performance and 4 efficiency cores, so half the workers run on slower cores, and a generation finishes only when its slowest evaluation does. The slowest SVM evaluation took 44 s (B) and 71 s (A) inside a worker. Summed worker time also grows (B Isolation Forest: 24 min of evaluation work vs 12 min serial).
  3. **Timing noise is large.** The same B Isolation Forest run took 2.5 min in the disturbed run and 3.5 min in the clean one. Differences under about 1 min per run are not meaningful.

## 2026-12-01: Phase 2.3 Accuracy variants (Pipeline B without token columns)

- **What:** `python -m src.accuracy` on the new headline feature set: Pipeline B without the two token columns (26 PSO features; test 1,533 benign / 270 suspicious). For each model:
  - V0: SMOTE in each training fold, default decision rule (baseline);
  - V1: class weights instead of SMOTE, with GA rerun;
  - V2: V0 plus a threshold tuned on out-of-fold training scores;
  - V3: V1 plus a tuned threshold.

  The variant is chosen per model by inner-CV F1 on the training set only, under a rule fixed in the plan. Test results are reported for all variants, with 95% bootstrap intervals (2,000 resamples). Results: `results/phase2_3_accuracy_20261130_224910.{json,md}`. Plan: `docs/PHASE2_3_PLAN.md`.
- **Why:** PLAN 2.3. The paper balances classes with SMOTE (Section 4.2.4) and uses default decision rules; these variants depart from it on purpose and are labelled "optimised".
- **Number:** test F1, and the difference from V0 with its 95% interval:

  | Model | V0 (baseline) | V1 class weights | V2 tuned threshold | V3 both | Chosen by CV |
  |---|---:|---:|---:|---:|---|
  | XGBoost | 0.9497 | 0.9392 (-0.011 [-0.029, +0.008]) | 0.9452 (-0.005 [-0.015, +0.005]) | 0.9444 (-0.005 [-0.023, +0.012]) | V1 |
  | SVM | 0.8416 | 0.8435 (+0.002 [-0.011, +0.015]) | **0.8792 (+0.038 [+0.013, +0.063])** | 0.8644 (+0.023 [+0.005, +0.042]) | **V2** |
  | Isolation Forest | 0.1267 | n/a | 0.2605 (flags every account) | n/a | V2 (degenerate) |

  - XGBoost V0: 12 false alarms, 15 missed. SVM V0 to V2: false alarms 70 to 27, missed 23 to 37.
  - Check: the V0 code path reproduces the committed with-token Pipeline B GA test metrics exactly.
  - Without the token columns, the baseline drops from F1 0.9834 to 0.9497 (XGBoost) and from 0.9252 to 0.8416 (SVM).
  - Run: 32 min (GA for no-token V0 and V1; SVM V0 alone 19 min).
- **Surprise:**
  1. **Nothing beats the plain XGBoost baseline.** Every XGBoost variant is within noise of V0. Cross-validation picked V1, which scored lower on test, but the gap's interval includes 0, so no variant is distinguishable from the baseline. The pre-registered choice stands and is reported as no gain.
  2. **Threshold tuning helps SVM, and this is the only real gain.** It is the only change whose interval excludes 0. It trades recall for precision (0.779 to 0.896 precision, 0.915 to 0.863 recall).
  3. **Isolation Forest's "improvement" is meaningless.** Its anomaly ranking is inverted (ROC-AUC below 0.5), so the F1-maximising threshold flags all 1,803 accounts (F1 = 0.26 from prevalence alone, MCC 0). Reported, not counted as a gain; Phase 3.5 would address orientation.
  4. **Hyperparameters sit on search bounds without the token column.** SVM C = 100 (the upper bound) in V0 and V1; XGBoost V0 learning rate = 1.0 (upper bound); Isolation Forest contamination = 0.5 (upper bound). The bounds were chosen to contain the paper's tuned values, so better settings may lie outside them.

## 2026-12-01: Phase 2.4 Ablation: PSO and GA do not earn their place

- **What:** `python -m src.ablation`, XGBoost on Pipeline B without token columns. Two feature sets (PSO's 26 features vs all 45 candidates) crossed with three tuning methods (GA; random search with the same 663 evaluations; Table 5 defaults). All arms use the same stratified 5-fold CV with fold-wise SMOTE and F1 fitness. Results: `results/phase2_4_ablation_20261130_230059.{json,md}`.
- **Why:** PLAN 2.4: "State plainly if PSO/GA do not win." The paper credits PSO (Section 4.2.3) and GA (Section 4.3) for its results, but never compares either with a simpler alternative at equal budget.
- **Number:** test F1, with the difference from PSO + GA and its 95% bootstrap interval:

  | Arm | Inner-CV F1 | Test F1 | vs PSO + GA |
  |---|---:|---:|---:|
  | PSO + GA (the paper's method) | 0.9336 | 0.9497 | - |
  | PSO + random search | 0.9370 | 0.9536 | +0.004 [-0.009, +0.017] |
  | PSO + defaults | 0.9339 | 0.9478 | -0.002 [-0.014, +0.010] |
  | all features + GA | 0.9393 | 0.9575 | +0.008 [-0.007, +0.023] |
  | all features + random search (best CV) | 0.9414 | 0.9575 | +0.008 [-0.008, +0.025] |
  | all features + defaults | 0.9351 | 0.9610 | +0.011 [-0.002, +0.026] |

- **Surprise:**
  1. **Neither PSO nor GA wins.** No arm is distinguishable from PSO + GA on test, and both simpler choices are at least as good. Skipping feature selection is never worse; random search matches or beats GA at the same budget; untuned defaults on all features have the highest test F1.
  2. **GA's best CV score (0.9336) is no better than the untuned defaults' (0.9339) on the same features.** GA starts from random settings and never evaluates the defaults, so 663 evaluations bought nothing here.
  3. **The headline model is unchanged.** It stays as pre-registered in Phase 2.3 (PSO features, CV-chosen variant), but the write-up reports that a simpler pipeline does as well.

## 2026-12-01: Phase 3.3 SHAP explanations (PR #17, #19)

- **What:** `python -m src.explain`. SHAP (TreeExplainer) for the final model (XGBoost V1, Pipeline B without token columns), an untuned all-features XGBoost, and the with-token model. Results: `results/phase3_3_shap_20261130_232002.{json,md}`, figures `results/figures/phase3_3_shap_*.png`, write-up `docs/SHAP.md`.
- **Why:** PLAN 3.3. The paper offers no explainability and claims PSO selects the most significant features (Section 4.2.3).
- **Number:**
  - Top features of the final model: distinct ERC20 senders (17%), active span (12%), distinct Ether senders (11%) and smallest ERC20 value received (10%).
  - 5 of the top 10 are in the paper's Table 2. Within the final model, 9 of the 26 PSO features carry 80% of the importance and 7 are never used.
  - All-features model: its most important feature (`total_erc20_tnxs`, 18%) was dropped by PSO, and PSO's 26 features carry only 64% of its importance.
  - With-token model: `erc20_most_sent_token_type` holds 44% of all importance, 4.3 times the next feature.
  - Additivity error is below 1e-5, and the values match XGBoost's built-in contributions exactly. All three refits reproduce their recorded F1.
- **Surprise:**
  1. **PSO's selection is not "the most significant features".** It drops the all-features model's top feature.
  2. **Two more near-labels remain without the token columns.** All 873 test accounts with no ERC20 transfers are benign. 93 accounts whose smallest ERC20 receipt is exactly 1.337 are all suspicious (34% of the suspicious test accounts). Together with the 829 dropped all-suspicious rows (Phase 1.2), this suggests benign and suspicious accounts were collected differently, which makes the dataset easier than real-world detection.
  3. **Privacy fix (PR #19).** The first SHAP results file (#17) listed the real Ethereum address of every test account. It was replaced with a version that has row indices only, and no tracked file now contains a real address. The removed file remains in git history (commit 5c8344e); purging it would need a history rewrite, which is left to the repo owner.

## 2026-12-01: Demo website on GitHub Pages (PR #18)

- **What:** a static site in `site/`, deployed by `.github/workflows/pages.yml` to https://rohpod.github.io/ethereum-suspicious-account-detection/ (checked: HTTP 200). `python -m src.site_data` writes `site/data/` from the committed results and the final model. Write-up: `docs/WEBSITE.md`.
- **Why:** the user asked for a simple frontend demo on a deployed website.
- **Number:** the site covers all 1,803 test accounts (1,770 correct, 18 false alarms, 15 missed: the final model). For each account it shows the top-5 XGBoost contributions. It has no libraries and works at 320-1280 px in light and dark mode.
- **Surprise:** none in the results. Privacy: accounts appear only as "Test account #0001" and so on, and generation refuses to write any address-like string. The five raw feature values per account could in principle be matched back to the public dataset; this is stated on the site.

## 2026-12-01: Method on a second cryptocurrency: Elliptic Bitcoin dataset (PR #20)

- **What:** `python -m src.elliptic` applies Pipeline B to the Elliptic Bitcoin dataset: split first, scaler, PSO, SMOTE, then GA-tuned XGBoost. The data is 46,564 labelled transactions (4,545 illicit, 42,019 licit) with 165 anonymised features.
  - **Splits:** the main split is by time (train on steps 1-34, test on steps 35-49), following Weber et al. 2019; a random 80/20 split is the comparison.
  - **Arms:** XGBoost defaults on all features; XGBoost defaults on PSO features; PSO + GA XGBoost (the method); Random Forest defaults.
  - **Files:** results in `results/ext_elliptic_all_20261201_002958.{json,md}`; write-up in `docs/ELLIPTIC.md`.
- **Why:** the user asked whether the method works on another cryptocurrency. The paper claims scalability and robustness but tests a single Ethereum dataset. The trained model cannot transfer, because the features differ, so this tests the method.
- **Number:** illicit-class F1 with 95% bootstrap intervals.

  | Arm | By time (main) | Random 80/20 |
  |---|---:|---:|
  | XGBoost defaults, 165 features | 0.817 [0.799, 0.835] | 0.953 [0.943, 0.963] |
  | XGBoost defaults, 84 PSO features | 0.808 [0.789, 0.827] | 0.953 [0.943, 0.963] |
  | PSO + GA XGBoost (the method) | 0.800 [0.781, 0.819] | 0.957 [0.947, 0.966] |
  | Random Forest defaults | 0.820 [0.801, 0.838] | 0.928 [0.915, 0.940] |

  - **The method on the time split:** precision 0.887, recall 0.729, PR-AUC 0.812.
  - **Reference point:** Weber et al.'s best non-graph model (Random Forest) scored F1 0.788 (their Table 1, checked).
  - **Run time:** about 86 min per split, mostly PSO, sharing the CPU with other jobs.
- **Surprise:**
  1. **The method works in absolute terms but adds nothing.** PSO and GA give no measurable gain over untuned XGBoost or Random Forest, as on Ethereum (Phase 2.4). PSO's only benefit is halving the feature count.
  2. **Every model collapses after the dark-market shutdown at step 43.** Pooled F1 is about 0.90 on steps 35-42 and about 0.03 on steps 43-49, with recall near 2%. A random split, as the paper uses, hides this: F1 0.96.
  3. **GA's CV estimate overstates the time-split result.** Its CV F1 was 0.967, against a test F1 of 0.800, because random folds mix past and future. On the random split the two agree (0.953 vs 0.957).

## 2026-12-01: Phase 5 Clean-clone rerun and final write-up

- **What:** a fresh `git clone` of `main` at `v2-optimised` (0bf90f3) into `~/eth-clean-clone`. Setup used `uv venv --python 3.14` and `uv pip install -r requirements.txt`. All 14 committed cache files were deleted, then every README step was rerun in order, from tests through the final model (2 h 13 min, sharing the CPU). The clone was then updated to `main` after PR #20, and `python -m src.explain` and `python -m src.site_data` were rerun on its own freshly computed caches. Each key result was compared with the committed one (tolerance 1e-9): best hyperparameters, test F1 and confusion matrices for all GA runs; every default-model metric; every Phase 2.3 variant and Phase 2.4 arm; the SHAP report; and the website data. Logs are in `~/eth-run-logs/clean_clone/`.
- **Why:** PLAN 5.2. Someone else must be able to reproduce every number from the README alone.
- **Number:**
  - 161 tests passed, 2 skipped.
  - All 13 result families compared are **identical**: Pipeline A defaults; GA for A (PSO and Table 2), L1 and B; accuracy variants; ablation.
  - The SHAP report and the website's `accounts.json` and `features.json` are byte-identical. `summary.json` differs only in the recorded source file names, which carry new timestamps.
  - Not rerun: the Elliptic extension, about 3 hours of PSO, whose own rebuild from caches gave identical metrics; and the optional profiling and speed checks.
- **Surprise:** **the README's setup step failed as written.** `python3.14` is not on PATH on a current macOS with Homebrew, which now ships 3.15. The README now uses `uv venv --python 3.14`, with plain venv as the alternative.

## Paper inconsistencies status

Audit of all 13 paper inconsistencies from PLAN.md Section 3 assessed against findings through Phase 2.0:

1. **SMOTE contradiction (Section 5 says SMOTE on training folds only, but counts 15,324 and 12,259/3,065 split imply SMOTE before split):** **Confirmed.** Published dataset counts (15,324 total; 12,259 train / 3,065 test) are replicated exactly ($\Delta = 0$) when SMOTE precedes the split (contaminating Pipeline A test data with 40.62% synthetic accounts), whereas fold-wise SMOTE in Pipeline B produces 1,803 natural test accounts.
2. **Leakage order (Scaling, PSO on whole dataset, and SMOTE all precede split):** **Confirmed.** Published Algorithm 6 steps leak test distribution into scaling, PSO, and SMOTE; isolating them to training data in Pipeline B yields default XGBoost accuracy 0.9945 vs Pipeline A's 0.9967, where that the difference is within noise cannot be excluded.
3. **Cleaning removes mostly suspicious accounts (2,178 -> 1,328 suspicious vs 7,663 -> 7,662 benign):** **Confirmed.** Dropping numeric NaNs across ERC20 features removes 829 suspicious accounts and 0 benign accounts, demonstrating that missingness in the tabular dataset is label-linked.
4. **Class counts differ between 4.1 (7,663/2,178) and 4.2.4 (7,662/1,328):** **Confirmed.** Section 4.2.4 represents post-cleaning counts; raw CSV has 7,662/2,179, and cleaning produces 7,662/1,350 (leaving a 22-account gap with the paper's 1,328). *Update 2026-11-30: the paper's 851 dropped rows match the 851 empty `ERC20_most_rec_token_type` cells; the 22-row gap is benign rows, see Phase 1.9.*
5. **Confusion-matrix labels (TP+FN sum fluctuations across models):** **Confirmed.** All six paper confusion matrices exhibit invariant row totals ($TP+FP = 1,544$ and $TN+FN = 1,521$), confirming the test set was constant and authors inverted scikit-learn's confusion matrix indexing (`[[TN, FP], [FN, TP]]` interpreted as `[[TP, FP], [FN, TN]]`).
6. **Figures 13/14 text swapped (IF before/after GA descriptions):** **Confirmed.** Figure 13 caption reads "before GA" while its narrative text describes "after GA", and Figure 14 caption reads "after GA" while its narrative text describes "before GA".
7. **Fitness metrics unclear (PSO RMSE 0.3443 vs GA fitness 0.878->0.918 in Table 4, typos in Table 4):** **Confirmed.** Table 4 GA fitness progression (0.878 -> 0.918) matches none of the models (XGBoost 0.971/0.995, SVM 0.924/0.986, IF 0.131/0.495), and generational summary statistics contain printed typos (Gen 6 min 0.982 > avg 0.898; Gen 13 std 0.1524).
8. **Feature count (Text says 49; Table A2 lists 45 features; raw data has 47 candidate features):** **Confirmed.** Raw dataset contains 51 total columns (47 feature candidates, 3 identifier columns, 1 label); Table A2 lists 45 features plus 3 identifiers; paper narrative text reports 49 features.
9. **IF is unsupervised but tuned with supervised accuracy:** **Confirmed.** Tuning unsupervised Isolation Forest with supervised metrics drives hyperparameters to search bounds (contamination at ceiling 0.4979), while ROC-AUC below 0.5 (0.1356 default, 0.1966 GA after the 5-fold rerun) indicates inverted ranking of anomaly scores relative to suspicious labels.
10. **GA budget (Text says 1,000 evals; Table 4 shows 616 evals):** **Confirmed.** Table 4 generation evals sum to 616, consistent with `eaSimple` evaluating only modified offspring (~625-663 evals) rather than a fixed grid of 1,000 evaluations.
11. **Table 10 baselines (Match paper's default XGBoost [0.975]; std of accuracy 0.109 unexplained):** **Confirmed.** Table 10 Alarab et al. XGBoost numbers reproduce Table 8 default XGBoost exactly, while reported CART and LOF accuracy/MAE pairs violate arithmetic consistency ($1 - \text{Acc} \ne \text{MAE}$).
12. **"50 million transactions" vs 9,841 account-level rows:** **Not testable.** The provided dataset consists strictly of 9,841 aggregated account-level feature vectors; raw transaction-level blockchain logs were not released.
13. **Unspecified hyperparameters and procedures:** **Confirmed.** Critical implementation details (PSO coefficients, swarm size, discretization threshold, GA mutation/crossover probabilities and fitness metric, SMOTE neighbors, categorical token encoding) were unspecified in the paper and required explicit baseline assumptions documented in `docs/ASSUMPTIONS.md`. Correction (2026-11-30): CV folds are not unspecified; Section 5 gives stratified 5-fold CV, now used for GA fitness.

