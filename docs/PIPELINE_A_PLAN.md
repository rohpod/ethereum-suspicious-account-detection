# Pipeline A: audit and proposed changes

Status: **done.** Code changes on branch `phase1.9-pipeline-fixes` (2026-11-12); all runs finished without errors and docs updated on 2026-11-30. Audit date: 2026-11-06. Only change 13 (tag `v1-baseline`) is left, after sign-off.

Results of each change:
- 1 (5-fold GA): `results/phase1_6_ga_*_pso_20261130_*.json`, `results/phase2_0c_ga_*_20261130_*.json`. Moves on A are under 0.001; on B, XGBoost F1 +0.0128 and SVM F1 -0.0098. Ranking XGBoost > SVM > IF still holds.
- 2-3 (paper-orientation precision/recall, Table 8 MAE): `results/phase1_8_benchmark_20261130_181023.md`, section 3b.
- 4 (paper's parameters): `results/phase1_9_paper_params_20261130_181020.json`. SVM 0.9883 (our GA 0.9886), so GA search does not explain the gap to the paper's 0.87.
- 5 (Table 2 GA): `results/phase1_6_ga_*_table2_20261130_*.json`; no "not eval" cells remain.
- 6-9 (corrections): `docs/FINDINGS.md` Phase 1.9 entry, `docs/ASSUMPTIONS.md`, `docs/QUESTIONS.md`, `PLAN.md` Section 3 item 13. Figures re-verified against the raw CSV.
- 10 (token proxy): `results/phase1_9_token_proxy_20261130_191431.json`. Default SVM drops 0.23 accuracy on A without the column; XGBoost 0.009.
- 11-12: benchmark reads real counts (all checks PASSED); committed PSO caches unchanged.

Reference: El-Attar et al., Cryptography 2025, 9, 63 (`docs/paper.pdf`).

## Purpose

Pipeline A should replicate the paper and set the project baseline. This document records where Pipeline A agrees with the paper, where it does not, and what should change. Each proposal is judged against the paper's text, not against our existing code.

**Verdict:** the stage order and the PSO algorithm follow the paper, but Pipeline A is not yet exactly as expected. One value the paper states is not used (CV folds), the benchmark compares unlike metrics, and some of our documented explanations are wrong.

**Limits of this audit:** it was read-only. At audit time `.venv` was broken (Homebrew had removed Python 3.14; since rebuilt), so tests and pipelines were not rerun. Stored results and the raw CSV were inspected directly. Figures could not be viewed, only their captions and surrounding text.

**Decisions already made:**
- PSO runs as the paper prescribes, with no forced feature count. A difference from the paper's 14 is accepted because the paper leaves settings unspecified.
- PSO features stay the headline. Table 2 is a comparison arm.
- The token columns stay in the PSO pool, and their impact is measured separately.

## Already consistent with the paper

| Paper statement | Source | Pipeline A |
|---|---|---|
| Order: clean, z-score, PSO, SMOTE, split | Section 4.2 | Same |
| PSO on the whole dataset | Algorithm 6, step 2 | Same |
| 15,324 accounts after SMOTE | Section 4.2.4 | 15,324 |
| 12,259 train / 3,065 test | Section 4.2.5 | 12,259 / 3,065 |
| PSO update rules, 50 iterations, alpha 0.99, RMSE | Section 4.2.3, Eq. 8-11, Algorithm 1 | Same |
| GA population 50, 20 generations, roulette selection | Sections 4.3 and 5 | Same |
| Default and tuned hyperparameters | Tables 5-7 | Same |
| XGBoost ranks above SVM, and SVM above IF | Tables 8-9 | Reproduced |

## Proposed changes, by what the paper says

### Directly required by the paper

**1. Use 5-fold CV for GA fitness.**
- Paper: Section 5 specifies "stratified 5-fold cross-validation". It is the only fold count the paper gives.
- Now: 3-fold, logged as unspecified (`config/config.yaml:133`, `docs/ASSUMPTIONS.md:69`, PLAN Section 3 item 13).
- Change: `ga.cv_folds: 5` for Pipeline A, then rerun GA. `pso.fitness.cv_folds` stays at 3 because the paper gives no PSO fold count.
- Caveat: the paper does not explicitly tie those folds to GA fitness. The same sentence says SMOTE ran only on training folds, which Pipeline A does not follow because the paper's counts contradict it (PLAN Section 3 item 1). We would take the fold count from that sentence and still keep SMOTE before the split.

**2. Compare precision and recall the way the paper computed them.**
- Paper: Eq. 13-14 applied to the Tables 8-9 cells. Row totals are 1,544 and 1,521 for all six models, matching Section 5's benign and suspicious counts. So the printed "TP" is correctly classified benign, which makes the paper's "precision" benign recall and its "recall" benign precision. This reading is an inference from the numbers.
- Now: `src/benchmark.py:189` subtracts our suspicious-class values from the paper's values.
- Change: add columns using the paper's orientation, reusing `paper_layout_check` (`src/evaluate.py:149`). Keep the suspicious-class columns, since PLAN Section 3 item 5 asks for both readings.

**3. Add the missing Table 8 MAE values.**
- Paper: Table 8 gives 0.03, 0.26 and 0.30.
- Now: absent from `paper_results.default`, so the benchmark shows a blank.
- Change: add them to `config/config.yaml`.

### Tests the paper's published values directly

**4. Evaluate the paper's tuned hyperparameters as published.**
- Paper: Tables 5-7 publish the GA results for all three models.
- Now: these values are only displayed for comparison and were never trained on.
- Change: add `--paper-params` to `src/ga.py`, reusing `evaluate_ga_on_test`, on both feature sets. This separates differences in the pipeline from differences in GA search.

**5. Run GA on the paper's Table 2 features.**
- Paper: Table 2 publishes the 14 selected features, and Algorithm 6 tunes models on the selected subset.
- Now: default models ran on Table 2, but GA did not, so those benchmark cells read "not eval".
- Change: run `python -m src.ga --feature-set table2` for each model. This is a comparison arm and does not replace PSO features.
- Required first: `src/ga.py:811` leaves the feature set out of the filename, so a Table 2 run would silently replace PSO results in the benchmark. Select GA files by their stored `feature_set` field.

### Correcting our account of the paper

No pipeline code changes. These fix what our documents say.

**6. Cleaning counts (Section 4.2.1).**
- Paper: 851 instances of missing data across 25 features, leaving 8,990 accounts.
- Observed: `ERC20_most_rec_token_type` has exactly 851 empty cells, and exactly 25 columns contain empties. 9,841 - 851 = 8,990. So the paper's figures match the raw CSV, and our note calling the gap "unresolvable" is wrong.
- Remaining conflict: dropping those rows leaves 7,640 benign and 1,350 suspicious. Section 4.2.4 says 7,662 and 1,328. The 22 extra rows are benign, and 1,328 looks like 8,990 - 7,662, which is inference.
- Decision: keep 9,012 rows. Sections 4.2.4 and 4.2.5 (15,324, 12,259, 3,065) need all 7,662 benign accounts, so the paper's numbers cannot all hold on one dataset. This is a deliberate deviation from 8,990, and the docs should say so.

**7. Missing-value counts (Section 4.2.1).**
- Our figures of 2,697 and 871 token NaNs include a real token named `None`, which pandas parses as missing (841 empty + 1,856 `None`; 851 empty + 20 `None`).
- Correct the "1,891 benign rows" and "5,771 benign" arguments in `docs/FINDINGS.md` and `docs/ASSUMPTIONS.md:20`. Literal empties touch 860 rows (31 benign, 829 suspicious).

**8. Claims attributed to the paper.**
- `ga.metric` is marked "paper 4.3", but the paper never names a GA fitness metric. Mark it as an assumption.
- Section 4.3 says SVM kernel type was searched. Table 6 lists only C and gamma. The SVM kernel row should state this instead of calling the kernel unspecified.
- PLAN Section 3 item 13 lists CV folds as unspecified. Correct it to reference Section 5.

**9. Isolation Forest and LOF results (Tables 8-10).**
- Paper: IF contamination is 0.1 by default and 0.3 after GA (Table 7).
- Observed: on a random split, about those shares of test rows should be flagged, and ours are (10.9% at default). The paper's matrices split about 46/54 and 50/50 across predicted classes, which does not fit those settings.
- Change: record this in `docs/FINDINGS.md`. Do not tune toward these numbers.

### Not prescribed by the paper

These do not make Pipeline A closer to the paper. They explain why it differs, or make the benchmark trustworthy.

**10. Measure the token column's impact.**
- Paper: Table A2 lists the token columns as features, and Table 2 does not select them. Section 4.2.3 reports RMSE 0.3443.
- Observed: PSO selected `erc20_most_sent_token_type`. On the 9,012 cleaned rows, blank is 1,191 suspicious and 0 benign, `0` is 0 and 4,399, and `None` or empty is 0 and 1,868. The rule "blank means suspicious" alone gives accuracy 0.9824 and RMSE 0.1328.
- Change: add `--token-proxy` to `src/diagnostics.py`, which needs `build_pipeline_a_data` to accept an explicit feature list. Run default models without the column, plus a PSO rerun without both token columns via `run_pso(..., pipeline="pipeline_a_no_token")`. Committed PSO results stay unchanged.

**11. Benchmark reliability.**
- `src/benchmark.py:622-627` looks up integer keys on JSON string keys, so it always returns the hard-coded 1,530 fallback. Fix the lookup and remove the fallbacks.

**12. Apply 5-fold GA to Pipeline B and rung L1 too.**
- Superseded the earlier idea of pinning B and L1 to 3 folds. Section 5 describes B's protocol (SMOTE only inside the training folds of stratified 5-fold CV), and L1 must match A and B for the ladder to stay comparable. All GA caches are therefore invalidated and every GA run is redone.
- Added guard: excluding PSO candidate columns under the default `pipeline_b` cache namespace raises, so the committed `pso_pipeline_b.json` cannot be overwritten by the token diagnostic.

**13. Close Phase 1.**
- Create the `v1-baseline` tag PLAN requires, after these changes are accepted.

## What will still differ from the paper

Stating these plainly so the baseline is not oversold:

| Item | Paper | Pipeline A | Why |
|---|---|---|---|
| PSO feature count | 14 | 22, of which 3 are all-zero columns, so 19 are informative | Paper does not say how positions become a subset. Our 0.5 threshold keeps about half the pool |
| PSO RMSE | 0.3443 | 0.0976 | Paper does not name the fitness model. This gap is large, not slight, and the token column may contribute |
| Cleaned rows | 8,990 | 9,012 | See change 6 |
| Suspicious after cleaning | 1,328 | 1,350 | See change 6 |
| Test split | 1,544 / 1,521 | 1,530 / 1,535 | Seed not stated in paper |
| SVM accuracy | 0.744 / 0.87 | 0.9377 / 0.9883 | Untested. Table 2 default gives 0.7005 |
| IF and LOF scores | 0.694 / 0.824 / 0.949 | 0.4395 / 0.4897 / 0.4349 | See change 9 |

## Not changing

Stage order, SMOTE before the split, unstratified split, seed 42, 9,012-row cleaning, PSO algorithm and decoding, Pipeline B and L1 results.

Follow-up outside this scope: Pipeline B's PSO also selected the token column, so its baseline may be inflated. Change 10 provides the evidence.

## Execution order

Code changes (1-5, 10-12) are done and verified (126 tests pass, existing PSO cache hashes still match the real data). The remaining runs, checks and doc updates are listed step by step in `docs/NEXT_STEPS.md`.

## Verification

- `python -m src.pipeline_a` still reproduces XGBoost `[[1529, 1], [9, 1526]]` and the 1,530 / 1,535 split.
- `pytest -q` and `RUN_SLOW_TESTS=1 pytest -q` pass.
- `paper_layout_check` still reproduces Tables 8-9 from the paper's six matrices.
- Pipeline B and L1 default runs (`python -m src.pipeline_b`) print a PSO cache hit and reproduce the committed `phase2_0b` metrics.
- A Table 2 GA run does not change the PSO rows of the benchmark.
- The new `phase1_8` output has no "not eval" GA cells, and all consistency checks pass.
- Any metric that moves after the 5-fold rerun is reported, including if a paper finding stops holding.
