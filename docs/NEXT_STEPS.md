# Next steps: run the fixed pipelines, then publish

> **Update 2026-11-30:** Steps 1-3 and the doc updates in Step 4 are done. Every run finished without errors, all numbers matched the table below, and every consistency check passed. Logs are in `~/eth-run-logs/`. Remaining: commit results and docs (Step 4.3), push and open the PR (4.4) once confirmed, and tag `v1-baseline` (4.5) after sign-off.

Hand-off for picking this work back up. Written 2026-11-12.

## Where things stand

- **Branch:** `phase1.9-pipeline-fixes`, with one local commit holding all code changes. **Not pushed.**
- **Rule:** push and open the PR only after every run below has finished without errors.
- **Done:** the code fixes for Pipelines A, L1 and B (see `docs/PIPELINE_A_PLAN.md`).
  - 126 tests pass and 1 slow test is skipped.
  - Lint: no new errors.
  - The existing PSO caches still match the real data, so PSO will not rerun.
- **Not done:** no pipeline has been run, no results exist yet, and README and the other docs are not updated.

## Before you start

```bash
cd ~/Developer/ethereum-suspicious-account-detection
git switch phase1.9-pipeline-fixes
source .venv/bin/activate          # Python 3.14.10; rebuilt 2026-11-12
python --version                   # expect 3.14.x
mkdir -p ~/eth-run-logs            # logs stay outside the repo
```

If `.venv` is missing or broken again (for example after a Homebrew Python upgrade), rebuild it:

```bash
uv venv --python 3.14 --clear .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Step 1: tests (about 2 min)

```bash
pytest -q 2>&1 | tee ~/eth-run-logs/01_pytest.log
```

Expect `126 passed, 1 skipped`. **If anything fails, stop here.**

Optional (slow): `RUN_SLOW_TESTS=1 pytest -q`.

## Step 2: runs, in this order

The whole sequence takes roughly 4-5 hours; SVM tuning is most of it. Times are estimates, not measured. Prefix long commands with `caffeinate -i` so the Mac doesn't sleep. **Stop at the first error and don't continue.**

Each command shows `<n>_<name>.log` as its log file. Log every command the same way, e.g. `... 2>&1 | tee ~/eth-run-logs/02_pipeline_a.log`.

| # | Command | Est. time | Check afterwards |
|---|---|---|---|
| 2 | `python -m src.pipeline_a` → `02_pipeline_a.log` | 10 s | PSO XGBoost matrix `[[1529, 1], [9, 1526]]`; test split 1,530 benign / 1,535 suspicious; Table 2 XGBoost `[[1512, 18], [14, 1521]]` |
| 3 | `caffeinate -i python -m src.ga --model xgboost` → `03_ga_xgb_pso.log` | ~7 min | Writes `results/phase1_6_ga_xgboost_pso_<ts>.json`; no `[GA CACHE]` line (the 5-fold change forces a fresh run) |
| 4 | `caffeinate -i python -m src.ga --model isolation_forest` → `04_ga_if_pso.log` | ~12 min | Same pattern |
| 5 | `caffeinate -i python -m src.ga --model svm` → `05_ga_svm_pso.log` | ~1 h | Same pattern |
| 6 | Steps 3-5 again with `--feature-set table2` → `06_ga_<model>_t2.log` | ~1.5 h | Writes `..._table2_<ts>.json` |
| 7 | `python -m src.ga --paper-params` → `07_paper_params.log` | ~1 min | Writes `phase1_9_paper_params_<ts>.json`; consistency checks PASSED |
| 8 | `python -m src.baselines` → `08_baselines.log` | 5 s | CART (PSO) acc 0.9935, LOF (PSO) acc 0.4349 (unchanged) |
| 9 | `python -m src.benchmark` → `09_benchmark.log` | 1 s | All three checks PASSED; the new `.md` has no "not eval" GA cells |
| 10 | `python -m src.pipeline_b` → `10_pipeline_b.log` | ~1 min | "Loaded PSO result from cache" for B. Defaults unchanged: B XGBoost acc 0.9945, SVM 0.9196, IF 0.7399, CART 0.9828, LOF 0.7022; L1 XGBoost 0.9945, SVM 0.9218 |
| 11 | `caffeinate -i python -m src.pipeline_b --rung l1 --ga xgboost` → `11_ga_l1_xgb.log` | ~6 min | Writes `phase2_0c_ga_l1_xgboost_<ts>.json` |
| 12 | `caffeinate -i python -m src.pipeline_b --rung b --ga xgboost`, then `--ga isolation_forest`, then `--ga svm` → `12_ga_b_<model>.log` | ~1.5 h | Writes `phase2_0c_ga_b_<model>_<ts>.json`; consistency checks PASSED |
| 13 | `python -m src.diagnostics --token-proxy` → `13_token_proxy.log` | ~5 min | Writes `phase1_9_token_proxy_<ts>.json` plus new caches `pso_pipeline_a_no_token.json` and `pso_pipeline_b_no_token.json` |
| 14 | `python -m src.benchmark_ladder` → `14_ladder.log` | 1 s | Writes `phase2_0d_ladder_benchmark_<ts>.{json,csv,md}` |

## Step 3: final checks

```bash
# Committed PSO caches must be untouched (expect no output):
git diff --stat results/cache/pso_pipeline_a.json results/cache/pso_pipeline_b.json

# Expected changes: new result files, rewritten GA caches, two new *_no_token PSO caches
git status --short results/

# Any failed consistency checks? (expect no output)
grep -l '"passed": false' results/phase1_*_2026111*.json results/phase2_*_2026111*.json 2>/dev/null
```

Change the `2026111*` date filter if you run on another day.

If any check gives unexpected output, or a step's numbers differ from the table, stop and don't push.

## Step 4: hand back to Claude

Say "runs finished", and mention any step that failed or looked odd. Logs are in `~/eth-run-logs/`. Claude will then:

1. **Verify:** read the new result files and check the numbers above.
2. **Update the docs.** Every number comes from a file in `results/`.
   - **`README.md`:**
     - Results table: A on PSO and on Table 2, paper's parameters, B.
     - Both precision/recall readings.
     - Caveats: 19 informative PSO features, the token proxy with its measured impact, the cleaning explanation, IF/LOF.
     - Reproduction steps with the new commands.
     - 5-fold timings and status.
   - **`docs/FINDINGS.md`:** one dated entry covering:
     - the 5-fold reruns, paper's parameters, Table 2 GA and the token-proxy impact;
     - corrections: the 851 empty cells, the `None` token, the 22 benign rows;
     - the IF contamination argument;
     - the note that the paper-orientation columns for Table 10 rows (CART, LOF) are an assumption, because those numbers come from other papers.
   - **`docs/ASSUMPTIONS.md`:**
     - GA folds, now from paper Section 5;
     - the cleaning reason and token NaN handling;
     - the SVM kernel note and the `ga.metric` source;
     - new rows for the paper-orientation mapping and the token diagnostic.
   - **`docs/QUESTIONS.md`:** update the Phase 1.2 cleaning gap.
   - **`PLAN.md`:** correct Section 3 item 13 (CV folds are given in Section 5).
   - **`docs/PIPELINE_A_PLAN.md`:** mark as done, with links to the result files.
3. **Commit** results and docs as a second commit on this branch.
4. **Push** the branch and open a PR to `main`, once you confirm.
5. **Tag `v1-baseline`** after you sign off on the merged results (PLAN.md Phase 1 exit).

## If a run fails

- Don't push and don't commit partial results.
- Keep the log and bring the error message back to Claude.
- Leave the files from successful steps in place: successful GA runs are cached, so they won't repeat. After the fix, rerun from the failed step.
- Only to start the whole sequence over, discard the uncommitted results:
  - run `git restore results/`;
  - run `git clean -n results/` to preview what would be deleted;
  - run it again with `-f` only once the list looks right.
- This also throws away successful runs.
