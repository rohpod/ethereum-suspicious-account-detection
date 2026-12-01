# Elliptic Bitcoin dataset: Pipeline B method test

Run timestamp (UTC): 20261201_002917. Protocol and discussion: docs/ELLIPTIC.md.

Labelled transactions: 46564 (4545 illicit, 42019 licit); 165 features; time steps 1-49.

## Random split

Train 37251 rows (3636 illicit), steps 1-49; test 9313 rows (909 illicit), steps 1-49.
PSO: 84 of 165 features (52 local, 32 aggregated), fitness on 10000 train rows; RMSE 0.1663 (all features 0.1819, always-licit 0.3124).
GA: best CV illicit F1 0.9526, 663 evaluations, params {'n_estimators': 235, 'gamma': 0.0, 'min_child_weight': 5.089080959819505, 'colsample_bytree': 0.4918707155213994, 'max_depth': 8, 'reg_lambda': 8.7693712023463, 'learning_rate': 0.12237964798878528}.

| Arm | Features | Precision | Recall | F1 [95% CI] | PR-AUC | ROC-AUC | MCC | TP | FP | FN | TN |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| (a) XGBoost defaults, all features | 165 | 0.988 | 0.921 | 0.953 [0.943, 0.963] | 0.987 | 0.998 | 0.949 | 837 | 10 | 72 | 8394 |
| (b) XGBoost defaults, PSO features | 84 | 0.980 | 0.927 | 0.953 [0.943, 0.963] | 0.986 | 0.997 | 0.949 | 843 | 17 | 66 | 8387 |
| (c) PSO + GA-tuned XGBoost (method) | 84 | 0.986 | 0.930 | 0.957 [0.947, 0.966] | 0.986 | 0.997 | 0.953 | 845 | 12 | 64 | 8392 |
| (d) Random Forest defaults, all features, no SMOTE | 165 | 0.996 | 0.868 | 0.928 [0.915, 0.940] | 0.979 | 0.996 | 0.923 | 789 | 3 | 120 | 8401 |
| (e) XGBoost defaults, all features, no SMOTE | 165 | 0.993 | 0.921 | 0.955 [0.945, 0.965] | 0.988 | 0.998 | 0.952 | 837 | 6 | 72 | 8398 |

Timings (s): split_and_scale 0.2, pso 2824.6, smote 2.2, ga 2336.6
