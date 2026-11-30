# Phase 2.1: profile Pipeline B

Status: **done (2026-12-01).** Written 2026-12-01 on branch `phase2.1-profiling`, after `v1-baseline` (PR #13). Results: `results/phase2_1_profile_20261130_202132.md` (and `.json`); findings in `docs/FINDINGS.md`, Phase 2.1 entry.

## Outcome

Measured against the "What reading the code suggests" list below:

| Guess | Measured |
|---|---|
| 1. GA runs one evaluation at a time on one core | Confirmed for SVM, which is 59% of the run. XGBoost already uses several cores per fit |
| 2. Repeated fold-wise SMOTE costs time | **Wrong**: 0.6-3.1% of GA time |
| 3. Identical individuals are evaluated again | Confirmed (0-4 of about 20 in short runs). Costly for SVM: one duplicate took 22.5 s |
| 4. SVM time depends on hyperparameters | Confirmed: C and gamma near 0.01 take 13-22 s per evaluation; the GA's final choice fits in 0.37 s |
| 5. `tree_method="hist"` may give nothing | Confirmed: XGBoost 3.4 already uses `auto`, which selects `hist` |

Revised order for Phase 2.2, by measured share:
1. Run GA evaluations in parallel across the 8 cores, holding each model to one thread so XGBoost doesn't oversubscribe. Expected to matter most for SVM (59%) and Isolation Forest (23%).
2. Reuse the fitness of hyperparameter sets already evaluated. Fitness is deterministic (fixed folds and seed), so results should not change; to be verified.
3. Fold-wise SMOTE caching: under 3%, last.
4. Dropped: `tree_method="hist"` (already in effect).

Every 2.2 change will be checked against the full GA results from 2026-11-30, and Phase 2.5 will compare full runs only, because extrapolating from a reduced GA proved unreliable (SVM 74.7 vs 30.5 min).

Reference: El-Attar et al., Cryptography 2025, 9, 63 (`docs/paper.pdf`). PLAN.md Phase 2.

## Purpose

PLAN 2.1 says: "Time each stage (GA = about 600 to 1,000 model fits per classifier; SVM scales poorly with sample count)." Phase 2.2 (speed) and 2.5 (re-benchmark) must report a speed-up against this measurement, so it has to be done before any code gets faster.

**What the paper says.** Nothing measurable. The paper claims scalability and efficiency but reports no runtimes, hardware or timing table (PLAN Section 3 item 11). Its only budget figures are the GA settings (population 50, 20 generations, Section 4.3) and Table 4's 616 evaluations. So this phase has no paper number to match. It only measures our own pipeline. Nothing here changes a result.

## What we already know

From the 2026-11-30 run on an 8-core Mac (`~/eth-run-logs/00_status.txt`, `elapsed_seconds` in the result files):

| Stage | Pipeline A | Pipeline B |
|---|---|---|
| PSO (uncached) | about 40 s | not timed on its own |
| Default models, all five | about 5 s | about 4 s |
| GA XGBoost (5-fold) | 4 min 20 s | 7 min 19 s (663 evaluations) |
| GA Isolation Forest | 7 min 20 s | 12 min 2 s (637) |
| GA SVM | 40 min 48 s | 30 min 31 s (629) |
| GA total, three models | about 52 min | about 50 min |

GA is about 98% of the time. These totals don't show where inside GA the time goes.

## What reading the code suggests (to be confirmed by measurement)

1. **GA runs one evaluation at a time, on one core.** `GAFitness.__call__` (`src/ga.py:160`) loops over the 5 folds in turn, and DEAP evaluates individuals one by one. XGBoost may use several cores inside one fit; SVM and Isolation Forest use one.
2. **Pipeline B repeats the same SMOTE thousands of times.** With `smote_in_fold: true`, every evaluation reruns SMOTE on each of the 5 training folds. The folds and the seed never change, so all about 3,150 SMOTE runs per model give identical output. Their share of the time is unknown.
3. **Identical individuals are evaluated again.** DEAP's `eaSimple` re-evaluates every changed individual, including ones identical to an earlier evaluation. The paper's Table 4 has the same pattern (616 evaluations), so this matches the paper, but it costs time.
4. **SVM time likely depends on its hyperparameters.** Large C and gamma (our GA picked C near 100) usually make SVC fits much slower.
5. **XGBoost uses the library default tree method.** XGBoost 3.x already defaults to `hist`, so PLAN 2.2's `tree_method="hist"` may give nothing. It needs checking.

## Proposed work

### 1. Timing inside GA fitness (no behaviour change)

Add optional timing to `GAFitness`: for each evaluation, record the hyperparameters and the seconds spent in SMOTE, fit, predict and scoring, summed over folds. Off by default, so normal runs and cache hashes are unchanged. Store it as a list on the fitness object, not in the GA cache.

### 2. A profiling command: `python -m src.profiling`

Named `profiling`, not `profile`, because Python already has a module called `profile`. For Pipeline B it times:
- each data stage: load, clean, split, scale, token encoding, SMOTE on the training set;
- PSO uncached, writing to a separate cache namespace (`pipeline_b_profile`) so `results/cache/pso_pipeline_b.json` cannot change;
- each default model's fit and predict on the real training set;
- GA for each model with the timing from step 1. A full rerun costs about 50 minutes, so the default is a reduced budget (population 10, 2 generations, the same 5 folds). This gives per-evaluation cost and the SMOTE / fit / predict split, which then scales to the full budget. `--full` runs the real budget with caching bypassed and writes nothing to the GA caches.
- the Pipeline B training-set size, and SVM fit time on 25%, 50% and 100% of it, to test PLAN's "SVM scales poorly with sample count".

Output: `results/phase2_1_profile_<ts>.{json,md}` with per-stage seconds, each stage's share of the total, per-evaluation statistics (median, slowest 5%) per model, and machine details (CPU, cores, Python and library versions).

### 3. Token-column decision (from 2026-12-01)

Decision: **report both.** The headline Pipeline B baseline keeps `erc20_most_sent_token_type`, since paper Table A2 lists it as a feature. Every Phase 2 comparison also shows a B baseline without the token columns. The default-model numbers for that variant already exist (`results/phase1_9_token_proxy_20261130_191431.json`). GA on the no-token variant is not done yet; it is needed for 2.5, and its cost will be estimated from this profile. For 2.1 the profiler times both feature sets for the default models, since feature count changes fit time (22 vs 26 features).

### 4. Docs

- `docs/FINDINGS.md`: dated Phase 2.1 entry with the timing table and what dominates.
- `docs/ASSUMPTIONS.md`: the reduced profiling budget, and that timings are from one machine and one run.
- README: one line on the status, plus the new command.

### 5. Tests

- Timing does not change fitness values or GA results (same seed, timing on and off).
- The profiler never writes to `pso_pipeline_b.json` or any `ga_pipeline_*` cache.
- Output JSON has every stage, and the shares add up to about 100%.

## Not changing

Any model, metric, split, seed, cache key or committed result. This phase only measures.

## Run cost

Default profile: about 10-15 minutes, mostly uncached PSO and the reduced GA. `--full` adds about 50 minutes and is optional.

## Hand-off to Phase 2.2

The profile ranks speed-ups by measured share, not by guess. Expected order, to be confirmed: run GA evaluations in parallel across cores; cache the fold-wise SMOTE in B; skip evaluating identical individuals; then smaller items (XGBoost settings, early stopping). Each 2.2 change will be checked to leave GA results unchanged, or the change will be reported.
