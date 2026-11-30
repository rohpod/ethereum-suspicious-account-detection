# Phase 3.3: what the final model looks at (SHAP)

Status: done (2026-12-01). Run: `python -m src.explain` (about 10 s).
Results: `results/phase3_3_shap_20261130_231043.{json,md}`. Figures: `results/figures/phase3_3_shap_*.png`.

## Why this matters for the paper

- The paper offers no explainability. It never shows which features drive a prediction.
- It says PSO finds "the most significant features" (Section 5, Table 2).
- SHAP lets us test that claim against what a trained model actually uses.

## What SHAP is

- SHAP splits one prediction into a contribution per feature.
- The contributions add up exactly: base value + sum of contributions = the model's output.
- Here the output is in log-odds. Positive pushes towards "suspicious". Negative pushes towards "benign".
- The base value is the model's average output, -0.005 here (about 50% before any feature is seen; class weights balance the classes).
- Global importance = the average size of a feature's contribution over all test accounts (mean |SHAP|).
- We use `shap.TreeExplainer`, which is exact for tree models. Our check: contributions plus base match the model output to within 4e-6. They also equal XGBoost's own built-in SHAP (`pred_contribs`) exactly.

## Which model

- The project's final model (`src/final_model.py`): XGBoost, Phase 2.3 variant V1 (class weights), 26 PSO features, no token columns.
- Test set: 1,803 natural accounts (270 suspicious). Test F1 0.939.

## What drives suspicious-account predictions

Top 10 by mean |SHAP| on the test set. Meanings follow the paper's Table A2. Directions are read from the beeswarm plot.

| Rank | Feature | Share | In Table 2 | Plain meaning | Pushes towards suspicious when |
|---:|---|---:|:---:|---|---|
| 1 | `erc20_uniq_rec_addr` | 17.3% | no | Distinct addresses the account received ERC20 tokens from | it is not zero (zero = strongly benign) |
| 2 | `time_diff_between_first_and_last_mins` | 11.5% | yes | Minutes between first and last transaction | the account was active only briefly |
| 3 | `unique_received_from_addresses` | 11.0% | yes | Distinct addresses the account received Ether from | many different senders |
| 4 | `erc20_min_val_rec` | 10.3% | no | Smallest ERC20 value received | it is above zero |
| 5 | `total_transactions_including_tnx_to_create_contract` | 7.6% | yes | Total number of transactions | few transactions |
| 6 | `erc20_uniq_rec_contract_addr` | 7.2% | no | Distinct contracts the account received ERC20 tokens from | mixed; mostly small effects |
| 7 | `avg_val_received` | 7.2% | no | Average Ether received | small amounts |
| 8 | `avg_min_between_received_tnx` | 5.2% | yes | Average minutes between received transactions | short gaps |
| 9 | `erc20_total_ether_sent` | 3.8% | yes | Total ERC20 value sent | large totals |
| 10 | `min_val_sent` | 3.0% | no | Smallest Ether amount sent | large minimum |

In plain words: a suspicious account in this dataset tends to be short-lived, with few transactions. It receives from many senders, in small Ether amounts, at short intervals, and it has ERC20 token activity.

- The top 9 features carry 80% of total importance.
- 7 of the 26 PSO features are never used by the model (zero SHAP). 9 carry under 1% each.
- XGBoost's built-in gain importance agrees: 9 of the top 10 match, Spearman rank correlation 0.92.

Figures:
- `results/figures/phase3_3_shap_beeswarm_final.png`: every test account, per feature.
- `results/figures/phase3_3_shap_bar_final.png`: global ranking, coloured by Table 2 membership.

## Comparison with the paper's Table 2 and our PSO

- **Top 10 vs Table 2: 5 of 10.** The paper's 14 "most significant" features include half of what our model uses most. The top feature is not in Table 2.
- **Our PSO dropped 5 of the 14 Table 2 features** (`sent_tnx`, `received_tnx`, `total_erc20_tnxs`, `erc20_min_val_sent`, `erc20_max_val_sent`). So the final model cannot use them.
- **Does PSO keep what an unrestricted model uses?** We also explained an untuned XGBoost on all 45 no-token features (the Phase 2.4 arm "all features + defaults", test F1 0.961, reproduced exactly).
  - Its top 10: 7 were selected by our PSO. Its number 1 feature, `total_erc20_tnxs` (18%), was dropped by PSO. So were `received_tnx` (#7) and `sent_tnx` (#10).
  - Its top 10: 6 are in Table 2.
  - Of its top 26, PSO selected 17.
  - PSO's 26 features carry only 64% of its total importance.
  - Figure: `results/figures/phase3_3_shap_bar_all_features.png`.
- **Verdict on the paper's claim.** PSO does not find "the most significant features" in any strict sense. It keeps many useful ones but drops the single most used feature and keeps 7 the model never uses. The final model compensates with correlated features. For example, `erc20_uniq_rec_addr` stands in for `total_erc20_tnxs`: both are zero for almost exactly the same accounts (no ERC20 activity: 873 and 876 test accounts). This matches Phase 2.4: all 45 features do at least as well as PSO's 26.

## The token column is a label proxy

We explained the with-token Pipeline B XGBoost (Phase 2.0c GA parameters, fit on the SMOTE'd training set; test F1 0.983, reproduced exactly).

- `erc20_most_sent_token_type` ranks #1 with **44% of total importance, 4.3 times the next feature**.
- It is the largest single contribution for 85% of test accounts, and for 93% of truly suspicious ones.
- By raw value on the test set:

  | Raw token value | Accounts | Suspicious | Average token SHAP |
  |---|---:|---:|---:|
  | blank | 251 | 100% | +6.1 |
  | "0" | 873 | 0% | -7.8 |
  | missing | 370 | 0% | -7.6 |
  | a named token | 309 | 6% | -1.1 |

- For all 1,494 accounts with a blank, "0" or missing value, the token column is the largest contribution. A model does not need behaviour to score well with this column.
- This supports dropping both token columns from the headline (decided 2026-12-01). Figure: `results/figures/phase3_3_shap_bar_with_token.png`.

## Other near-labels the model leans on

SHAP also points at two simple value markers in the no-token data (test set):

- **No ERC20 transfers (`total_erc20_tnxs == 0`): 873 accounts, 0% suspicious.** Every suspicious account has ERC20 activity. This is the same group as token value "0". It is why `erc20_uniq_rec_addr = 0` gives the largest benign push.
- **`erc20_min_val_rec` exactly 1.337: 93 accounts, 100% suspicious**, which is 34% of all suspicious test accounts.
- These look like traces of how the dataset was collected, not general fraud behaviour. We cannot verify this; the dataset's source does not document labelling. A model trained here may not transfer to other Ethereum data.

## Per-account explanations (for the demo)

- The results JSON has `per_account`: base value (log-odds), and for each of the 1,803 test accounts its row index (no real addresses, by design), true label, prediction, score, margin and top 5 contributions.
- Each contribution gives the feature, its raw (unscaled) value and its SHAP value. Labels and plain meanings are under `per_account.feature_info`.
- Probability = 1 / (1 + exp(-margin)). The top 5 do not sum to the margin; the other 21 features make up the rest.

## Limitations

- **SHAP explains the model, not the world.** A high SHAP value means the model relies on a feature. It does not mean the feature causes fraud.
- **Correlated features share credit.** Many features overlap (counts, totals, ERC20 activity). Credit can move between them from one model to the next. Rankings below the top few are not stable.
- **One test set, one model fit.** No intervals on the rankings.
- **Path-dependent TreeSHAP** uses the training data's tree paths as background. An interventional background could shift small values.
- **Values are in log-odds**, so effects add up but are not percentages.
- **The beeswarm colours use scaled values.** The ordering is the same as raw values.

## Assumptions

| Item | Choice | Why |
|---|---|---|
| Explainer | `shap.TreeExplainer`, default (path-dependent), raw log-odds output | Exact for XGBoost; additive in the model's own units |
| Data explained | Natural test set (1,803 accounts) | The set the headline metrics come from |
| Global importance | Mean absolute SHAP per feature | Standard SHAP summary |
| Built-in importance | XGBoost `gain` (average gain per split; the sklearn default) | The usual "feature importance" readers see |
| Table 2 reference | `features.table2_reference` (14 features, "Unique ERC20 Sent address" read as `erc20_uniq_sent_addr`) | Same mapping as earlier phases; counting `erc20_uniq_sent_addr_1` as well does not change the overlap |
| With-token model | Pipeline B with token columns, GA params from `results/phase2_0c_ga_b_xgboost_20261130_182258.json`, fit on SMOTE'd train | As `src/accuracy.py` `fit_final(weighted=False)`; reproduces recorded test F1 |
| All-features model | Phase 2.4 arm "all features + defaults" (untuned, 45 features, SMOTE'd train) | Tests the PSO claim without a feature filter; reproduces recorded test F1 |
| Plain meanings | Table A2 wording, lightly edited ("benign transactions" in Table A2 read as normal transactions) | Table A2's "Sent Transaction" text says "benign", which cannot be right for a feature |
| Per-account top 5 | Largest absolute SHAP, raw feature values | What a reader needs to see why an account was flagged |
