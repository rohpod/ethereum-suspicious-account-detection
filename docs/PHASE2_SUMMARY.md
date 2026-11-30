# Phase 2 summary: leakage-safe pipeline, speed and accuracy

Status: **done (2026-12-01), tag `v2-optimised`.** This page is the PLAN 2.5 deliverable: the A-vs-B table and the before/after optimisation table. Every number comes from a file in `results/`. Details: `docs/FINDINGS.md` (Phase 2.0-2.4 entries).

## 1. Paper vs Pipeline A vs leakage-safe Pipeline B

Source: `results/phase2_0d_ladder_benchmark_20261130_191432.md`.

| Model (GA-tuned) | Paper accuracy | A (replication) | B (leakage-safe) accuracy | B F1 (suspicious) |
|---|---:|---:|---:|---:|
| XGBoost | 0.992 | 0.9971 | 0.9950 | 0.9834 |
| SVM | 0.87 | 0.9886 | 0.9762 | 0.9252 |
| Isolation Forest | 0.824 | 0.4891 | 0.3161 | 0.0980 |

- **A's test set is not comparable with B's.** A's is balanced and 41% synthetic. B's is natural: 1,533 benign and 270 suspicious, where always guessing "benign" already scores 0.850 accuracy. So B is reported with F1.
- **These numbers include the token column.** It leaks the label: a blank value always means suspicious.

## 2. New headline: Pipeline B without the token columns

From 2026-12-01 the headline drops both token columns (26 PSO features). Source: `results/phase2_3_accuracy_20261130_224910.md`.

| Model | With token column (B, V0) | Without (B, V0) |
|---|---:|---:|
| XGBoost F1 | 0.9834 | 0.9497 |
| SVM F1 | 0.9252 | 0.8416 |
| Isolation Forest F1 | 0.0980 | 0.1267 |

## 3. Before/after optimisation

### Speed (Phase 2.2)

Source: `results/phase2_2_speed_check_20261130_214336.md`. Results are identical to the serial runs.

| | Before | After | Speed-up |
|---|---:|---:|---:|
| All six GA runs (A and B, three models) | 102.2 min | 35.6 min | 2.9x |
| Full Pipeline B run | about 52 min | about 18 min | about 2.9x |

### Accuracy (Phase 2.3, headline feature set)

Each variant is chosen by inner-CV F1 on the training set; test intervals are 95% bootstrap.

| Model | Baseline F1 | Optimised (CV-chosen) | Test F1 | Change [95% CI] | Verdict |
|---|---:|---|---:|---:|---|
| XGBoost | 0.9497 | class weights (V1) | 0.9392 | -0.011 [-0.029, +0.008] | no measurable change |
| SVM | 0.8416 | tuned threshold (V2) | 0.8792 | +0.038 [+0.013, +0.063] | **real gain** |
| Isolation Forest | 0.1267 | tuned threshold (V2) | 0.2605 | flags every account | not a gain |

### Do PSO and GA help? (Phase 2.4)

Source: `results/phase2_4_ablation_20261130_230059.md`. **No.** At the same budget, random search matches GA, and using all 45 features matches PSO's 26. Untuned XGBoost on all features scores test F1 0.961, against 0.950 for PSO + GA. None of the differences is distinguishable from noise.

## 4. What Phase 2 shows, in plain English

1. **Fixing the paper's test leakage costs little.** XGBoost stays strong, at F1 0.98 with the token column.
2. **The token column is worth about 0.03 F1 for XGBoost and 0.08 for SVM.** It is a label proxy, so the honest headline leaves it out: XGBoost F1 0.95.
3. **The pipeline now runs about 3x faster with identical results.**
4. **On accuracy, only SVM gains, from a tuned threshold.** XGBoost was already as good as these tweaks allow.
5. **The paper's two optimisation stages, PSO and GA, add nothing measurable on this data.** A plain XGBoost does as well.
