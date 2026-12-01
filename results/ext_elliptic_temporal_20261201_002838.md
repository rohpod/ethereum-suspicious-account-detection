# Elliptic Bitcoin dataset: Pipeline B method test

Run timestamp (UTC): 20261201_002838. Protocol and discussion: docs/ELLIPTIC.md.

Labelled transactions: 46564 (4545 illicit, 42019 licit); 165 features; time steps 1-49.

## Temporal split

Train 29894 rows (3462 illicit), steps 1-34; test 16670 rows (1083 illicit), steps 35-49.
PSO: 84 of 165 features (48 local, 36 aggregated), fitness on 10000 train rows; RMSE 0.1492 (all features 0.1652, always-licit 0.3403).
GA: best CV illicit F1 0.9672, 663 evaluations, params {'n_estimators': 143, 'gamma': 0.0, 'min_child_weight': 1.6265918641232497, 'colsample_bytree': 0.7213645120858001, 'max_depth': 5, 'reg_lambda': 7.294008142275742, 'learning_rate': 0.32242893456186}.

| Arm | Features | Precision | Recall | F1 [95% CI] | PR-AUC | ROC-AUC | MCC | TP | FP | FN | TN |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| (a) XGBoost defaults, all features | 165 | 0.936 | 0.726 | 0.817 [0.799, 0.835] | 0.815 | 0.938 | 0.814 | 786 | 54 | 297 | 15533 |
| (b) XGBoost defaults, PSO features | 84 | 0.907 | 0.729 | 0.808 [0.789, 0.827] | 0.825 | 0.949 | 0.802 | 789 | 81 | 294 | 15506 |
| (c) PSO + GA-tuned XGBoost (method) | 84 | 0.887 | 0.729 | 0.800 [0.781, 0.819] | 0.812 | 0.940 | 0.792 | 789 | 101 | 294 | 15486 |
| (d) Random Forest defaults, all features, no SMOTE | 165 | 0.948 | 0.722 | 0.820 [0.801, 0.838] | 0.793 | 0.930 | 0.817 | 782 | 43 | 301 | 15544 |
| (e) XGBoost defaults, all features, no SMOTE | 165 | 0.881 | 0.729 | 0.798 [0.778, 0.817] | 0.799 | 0.928 | 0.789 | 790 | 107 | 293 | 15480 |

Illicit F1 per test time step:

| Step | Illicit | xgb_all | xgb_pso | xgb_pso_ga | rf_all | xgb_all_nosmote |
|---:|---:|---:|---:|---:|---:|---:|
| 35 | 182 | 0.975 | 0.978 | 0.965 | 0.972 | 0.964 |
| 36 | 33 | 0.943 | 0.943 | 0.892 | 0.930 | 0.877 |
| 37 | 40 | 0.776 | 0.776 | 0.812 | 0.758 | 0.794 |
| 38 | 111 | 0.939 | 0.944 | 0.935 | 0.948 | 0.930 |
| 39 | 81 | 0.949 | 0.929 | 0.918 | 0.932 | 0.943 |
| 40 | 112 | 0.800 | 0.779 | 0.773 | 0.772 | 0.777 |
| 41 | 116 | 0.964 | 0.960 | 0.943 | 0.964 | 0.957 |
| 42 | 239 | 0.865 | 0.862 | 0.866 | 0.882 | 0.862 |
| 43 | 24 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 44 | 24 | 0.057 | 0.051 | 0.091 | 0.054 | 0.043 |
| 45 | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 46 | 2 | 0.333 | 0.400 | 0.222 | 0.333 | 0.125 |
| 47 | 22 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 48 | 36 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 49 | 56 | 0.032 | 0.030 | 0.031 | 0.034 | 0.031 |

Timings (s): split_and_scale 0.1, pso 3293.2, smote 1.6, ga 1822.4
