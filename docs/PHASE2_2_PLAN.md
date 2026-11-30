# Phase 2.2: make GA faster without changing its results

Status: **done (2026-12-01).** Written 2026-12-01 on branch `phase2.2-speed`, which starts from `phase2.1-profiling` (PR #14). Results: `results/phase2_2_speed_check_20261130_214336.md` (and `.json`); findings in `docs/FINDINGS.md`, Phase 2.2 entry.

## Outcome

- **Same results:** all six full-budget GA runs (A and B; XGBoost, Isolation Forest, SVM) reproduced the 2026-11-30 serial results exactly: best hyperparameters, best CV fitness, evaluation count, test confusion matrix and metrics. The XGBoost one-thread risk did not occur.
- **Less time:** 102.2 min -> 35.6 min for all six (2.9x). Per run: B XGBoost 6.7x, B Isolation Forest 3.4x, B SVM 3.4x, A XGBoost 3.4x, A Isolation Forest 1.6x, A SVM 2.5x. A full Pipeline B run drops from about 52 min to about 18 min.
- **Below the estimate** for SVM and Isolation Forest (3-6x expected), because the M2's 4 efficiency cores are much slower and each generation waits for its slowest evaluation. 6 workers was slower than 8 for SVM (11.8 vs 9.0 min), so all cores is kept.
- **Changed from the plan:** verification did not use `--force`. A new command, `python -m src.speed_check`, runs the full GA with per-evaluation timing, which bypasses the cache, so no cache file was rewritten (all 14 byte-identical). Its results are written as `phase2_2_speed_check_*`, leaving the 2026-11-30 files as the baseline.
- Tests: 11 new (150 passed, 1 skipped).

Reference: El-Attar et al., Cryptography 2025, 9, 63 (`docs/paper.pdf`). PLAN.md Phase 2. Measurements: `results/phase2_1_profile_20261130_202132.md`.

## Purpose

PLAN 2.2 lists speed ideas. Phase 2.1 measured where the time goes: a full Pipeline B run takes about 52 minutes, and GA is 97% of it (SVM 59%, Isolation Forest 23%, XGBoost 14%). This phase makes GA faster.

**Rule for this phase: same results, less time.** Every change here must leave GA's chosen hyperparameters, fitness values and test metrics exactly as they are. Ideas that would change results move to 2.3 (accuracy) or 2.4 (ablation), where they are judged as method changes.

**Against the paper.** The paper fixes the GA budget (population 50, 20 generations, roulette selection; Section 4.3) and stratified 5-fold CV (Section 5). Nothing below changes any of these. The paper says nothing about how evaluations are scheduled on a computer, so running them in parallel or not repeating identical ones stays faithful to it. Its Table 4 counts 616 evaluations, which includes repeats; we keep reporting that count the same way so it stays comparable.

## Proposed changes, in order of measured payoff

### 1. Evaluate each generation's individuals in parallel

- **Measured:** SVM GA keeps about one core busy on an 8-core machine, and it is 59% of the run. Isolation Forest is also effectively one core.
- **Change:** a new setting `ga.n_workers` (default: number of cores). DEAP evaluates a generation through `toolbox.map`; we register a process-pool `map` that sends each individual to a worker. Each worker gets the training data once, when it starts, not once per evaluation. `map` returns results in order, and evaluation draws nothing from DEAP's random number stream, so the GA's choices should be unchanged.
- **Threads:** with 8 workers, XGBoost must use one thread per fit (`n_jobs=1` in the workers only), or 8 workers × 8 threads would oversubscribe the CPU. Default model fits and final test fits keep their current settings.
- **Risk:** XGBoost may not give bit-identical models with 1 thread vs many. That would change XGBoost fitness slightly and could change GA's path. To be measured on a full run, not assumed. If it differs, I report the size of the difference and keep the parallel setting only if you agree.
- **Expected gain:** a generation can only finish when its slowest evaluation does (SVM's slowest take 13-22 s). Estimate: SVM 3-6x faster, Isolation Forest 3-6x, XGBoost 1.5-2x, since it already uses about 5 cores. These are estimates; the full rerun gives the real numbers.

### 2. Do not re-evaluate identical hyperparameters

- **Measured:** short runs repeated 0-4 of about 20 evaluations. For SVM one repeat was the slowest setting, at 22.5 s.
- **Change:** remember the fitness of each decoded hyperparameter set (after rounding integers) within one GA run, and reuse it. Fitness is deterministic (fixed folds, fixed seeds), so a repeat would return the same number. A new setting, `ga.reuse_duplicates` (default on).
- **Reporting:** `evaluations` keeps counting what DEAP asked for, so it stays comparable with the paper's 616 and with our earlier 629-663. A new field, `unique_evaluations`, counts the model fits actually run.

### 3. Do fold-wise SMOTE once per fold, not once per evaluation

- **Measured:** 0.6-3.1% of GA time in Pipeline B. Small, but the change is simple and safe.
- **Change:** in Pipeline B (`smote_in_fold: true`), resample each of the 5 training folds once when GA starts, with the same seed, and reuse the result. SMOTE output depends only on the fold and the seed, so it is identical.

### Not doing here, and why

| PLAN 2.2 idea | Decision |
|---|---|
| XGBoost `tree_method="hist"` | Already in effect: XGBoost 3.4 uses `auto`, which selects `hist` (Phase 2.1). |
| Early stopping | Changes the fitted models, so GA results change. Moves to 2.3 or 2.4. |
| Cheaper model in PSO fitness | PSO is 3% of the run and the change alters feature selection. Not worth it. |
| Smaller GA budgets | Departs from the paper's population 50 × 20 generations. Moves to 2.4 (ablation). |

## Keeping caches valid

`ga.n_workers` and `ga.reuse_duplicates` only change speed, so they are left out of the GA cache hash, in the same way `smote_in_fold` already is for Pipeline A. The committed GA caches stay valid, and a run with the new settings reuses them.

## How it is verified

1. **Tests** on small synthetic data, for each model, with and without fold-wise SMOTE: parallel vs serial, reuse on vs off, and precomputed vs per-evaluation SMOTE all give the same best hyperparameters, fitness and logbook. Plus: the cache hash ignores the new settings; `unique_evaluations` ≤ `evaluations`.
2. **Full reruns on real data** with `--force` and the new settings, using the paper's full budget:
   - Pipeline B GA for XGBoost, Isolation Forest and SVM;
   - Pipeline A GA on PSO features for the same three models.

   Each must reproduce the 2026-11-30 results: the same best hyperparameters, best CV fitness and test metrics. For example, B SVM: C 43.66, gamma 0.769, test F1 0.9252. Any difference is reported with its size.
3. **Timing:** each rerun's wall time is compared with the 2026-11-30 run (B: 7.3, 12.0 and 30.5 min; A: 4.3, 7.3 and 40.8 min), and the profile is rerun. Phase 2.5 compares full runs only, because Phase 2.1 showed reduced-GA extrapolation is unreliable.
4. All result files from step 2 go under a new name (`phase2_2_ga_*`), so the 2026-11-30 files stay as the baseline.

The `--force` reruns rewrite the GA cache files with identical results (only the stored elapsed time changes). If any result differs, I restore the committed caches with `git restore` and report.

## Run cost

Before: about 52 min for B and 52 min for A. After: unknown until measured; the estimate is 15-25 min for both together.

## Afterwards

- `docs/FINDINGS.md`: Phase 2.2 entry with before/after timing and the result-identity checks.
- `docs/ASSUMPTIONS.md`: `n_workers`, `reuse_duplicates`, SMOTE precomputation, XGBoost threads in workers.
- README: status, and the timings in the reproduction steps.
- Next: 2.3 (accuracy). With GA faster, the no-token Pipeline B GA runs (decided 2026-12-01: report both baselines) also become cheap enough for 2.5.
