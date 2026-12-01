# Ethereum Suspicious-Account Detection

An open-source replication and honest evaluation of El-Attar et al., *"An Optimized Framework for Detecting Suspicious Accounts in the Ethereum Blockchain Network"*, Cryptography 2025, 9, 63 ([doi:10.3390/cryptography9040063](https://doi.org/10.3390/cryptography9040063)). The paper's framework uses PSO feature selection, SMOTE, XGBoost/SVM/Isolation Forest classifiers and GA hyperparameter tuning. To our knowledge, no open-source implementation of the complete framework existed before this one. This is a replication and evaluation study; it proposes no new method.

**Demo website:** https://rohpod.github.io/ethereum-suspicious-account-detection/ lets you pick a test account and see the model's risk score, verdict and the features behind it. Real addresses are not shown.

**Report:** [`docs/REPORT.docx`](docs/REPORT.docx) is the full write-up (Word).

## Key findings

1. **The paper's numbers reproduce if you follow it exactly** (GA-tuned XGBoost accuracy 0.997 vs 0.992 reported). However, its pipeline oversamples before splitting, so **41% of its test set is synthetic**.
2. **One input column nearly reveals the label.** In the cleaned data, a blank "most-sent token type" means suspicious every time. The single rule "blank means suspicious" scores F1 0.96 on its own.
3. **Honest result:** with a leakage-safe pipeline (split first, natural 85/15 test set) and without the token columns, **XGBoost detects suspicious accounts with F1 0.95** (12 false alarms and 15 missed among 1,803 test accounts, 270 of them suspicious). XGBoost remains the strongest of the paper's three models.
4. **The paper's two optimisation stages add nothing measurable.** At an equal budget, random search matches GA, all features match PSO's selection, and a plain XGBoost with default settings does as well (F1 0.96).
5. **We made GA 2.9x faster** (102 to 36 min for six runs) with bit-identical results. A tuned decision threshold improves SVM (F1 0.84 to 0.88); nothing measurably improves XGBoost.
6. **The dataset itself looks easier than real-world detection.** All 829 accounts with missing token data are suspicious, all 873 test accounts with no token transfers are benign, and 93 suspicious test accounts share the exact value 1.337 (see `docs/SHAP.md`).
7. **On a second cryptocurrency (Bitcoin, Elliptic dataset), the method works but does not hold up over time.** On a train-earlier, test-later split it reaches illicit F1 0.80, close to the best non-graph model of Weber et al. (2019, 0.788). PSO and GA again add nothing over an untuned XGBoost (0.82). Every model collapses after a dark-market shutdown at time step 43 (F1 pooled over steps 35-42 about 0.9, over steps 43-49 about 0.03), and a random split, like the paper's, hides that (F1 0.96). See [`docs/ELLIPTIC.md`](docs/ELLIPTIC.md).

## Results

All numbers come from files in `results/`; each table names its source.

**Paper vs replication vs leakage-safe** (GA-tuned, test accuracy; source: `results/phase2_0d_ladder_benchmark_20261130_191432.md`):

| Model | Paper | Pipeline A (replication) | Pipeline B (leakage-safe) |
|---|---:|---:|---:|
| XGBoost | 0.992 | 0.9971 | 0.9950 |
| SVM | 0.87 | 0.9886 | 0.9762 |
| Isolation Forest | 0.824 | 0.4891 | 0.3161 |

Accuracies are not comparable between columns. A's test set is balanced and 41% synthetic; B's is natural, where always guessing "benign" already scores 0.850. These Pipeline B numbers still include the token column.

**Headline: Pipeline B without the token columns** (suspicious-class F1; source: `results/phase2_3_accuracy_20261130_224910.md`):

| Model | With token column | Without (headline) | Optimised (chosen by CV, not test) |
|---|---:|---:|---:|
| XGBoost | 0.9834 | **0.9497** | 0.9392, class weights (no real change: -0.011 [-0.029, +0.008]) |
| SVM | 0.9252 | 0.8416 | **0.8792**, tuned threshold (+0.038 [+0.013, +0.063]) |
| Isolation Forest | 0.0980 | 0.1267 | not improved (a tuned threshold flags every account) |

The **final model** (`src/final_model.py`, used by the SHAP analysis and the website) is the CV-chosen XGBoost with class weights: F1 0.939. Its difference from the 0.950 baseline is within noise.

More detail: [`docs/PHASE2_SUMMARY.md`](docs/PHASE2_SUMMARY.md) (Phase 2), [`docs/SHAP.md`](docs/SHAP.md) (explainability), [`docs/ELLIPTIC.md`](docs/ELLIPTIC.md) (Bitcoin), [`docs/WEBSITE.md`](docs/WEBSITE.md) (demo), [`docs/FINDINGS.md`](docs/FINDINGS.md) (dated log of every run) and [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) (every setting the paper leaves out).

## Setup

Requires Python 3.14. On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

```bash
git clone https://github.com/rohpod/ethereum-suspicious-account-detection.git
cd ethereum-suspicious-account-detection
uv venv --python 3.14 .venv          # or: python3.14 -m venv .venv (if python3.14 is installed)
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/) downloads Python 3.14 if it is missing. Plain `python3.14 -m venv` needs a system Python 3.14; Homebrew now installs 3.15.

**Data (not included):**
- Ethereum: place `transaction_dataset.csv` at `data/transaction_dataset.csv`. It is the Kaggle dataset linked in the paper's Data Availability Statement; see `docs/ASSUMPTIONS.md`.
- Bitcoin (optional): unzip the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) into `data/elliptic_bitcoin_dataset/`.

## Reproduction

Run the commands in order. GA runs in parallel on all cores (`ga.n_workers: 0` in `config/config.yaml`; set it to 1 for serial). Results are identical either way. Times are wall-clock on an 8-core Apple M2. The commands that write PSO or GA results cache them in `results/cache/`, keyed by a hash of configuration and data. Pass `--force` to recompute.

```bash
# Phase 1: Pipeline A (the paper as written)
python -m src.data              # 1. validate dataset shape, columns, missingness
python -m src.preprocess        # 2. clean numeric NaNs, z-score
python -m src.evaluate          # 3. verify the paper's confusion matrices and formulas
python -m src.pso               # 4. PSO feature selection (~40 s)
python -m src.pipeline_a        # 5. SMOTE, 80/20 split, default models
python -m src.ga --model xgboost                            # 6. GA on PSO features (~1-2 min)
python -m src.ga --model isolation_forest                   #    (~3-5 min)
python -m src.ga --model svm                                #    (~16 min)
python -m src.ga --model xgboost --feature-set table2       # 7. GA on the paper's Table 2 features
python -m src.ga --model isolation_forest --feature-set table2
python -m src.ga --model svm --feature-set table2
python -m src.ga --paper-params # 8. the paper's own tuned hyperparameters (Tables 5-7)
python -m src.baselines         # 9. CART and LOF (Table 10)
python -m src.benchmark         # 10. paper-vs-A benchmark and consistency checks

# Phase 2: leakage-safe Pipeline B, speed, accuracy
python -m src.pipeline_b                                    # 11. default models on L1 and B
python -m src.pipeline_b --rung l1 --ga xgboost             # 12. GA on the ladder rungs
python -m src.pipeline_b --rung b --ga xgboost
python -m src.pipeline_b --rung b --ga isolation_forest
python -m src.pipeline_b --rung b --ga svm
python -m src.diagnostics --duplicates                      # 13. duplicate / train-test overlap
python -m src.diagnostics --token-proxy                     # 14. token label-proxy diagnostic
python -m src.benchmark_ladder                              # 15. A vs L1 vs B table
python -m src.profiling                                     # 16. stage timings (~5 min; optional)
python -m src.speed_check                                   # 17. parallel GA == serial results (~36 min; optional)
python -m src.accuracy                                      # 18. accuracy variants (~32 min)
python -m src.ablation                                      # 19. PSO/GA ablation (~10 min)
python -m src.final_model                                   # 20. refit and check the final model

# Phase 3 and extensions
python -m src.explain                                       # 21. SHAP explanations (~10 s)
python -m src.elliptic                                      # 22. method on the Bitcoin Elliptic dataset
python -m src.site_data                                     # 23. rebuild the demo site's data (site/data/)
python -m src.report                                        # 24. rebuild docs/REPORT.docx from results
```

- **Tests:** `pytest -q`. `RUN_SLOW_TESTS=1 pytest -q` also runs the real-data tests.
- **Clean-clone check:** the whole sequence was rerun from a fresh clone with every cache deleted; see `docs/FINDINGS.md` (Phase 5 entry).
- **Website:** pushing changes under `site/` to `main` redeploys GitHub Pages (`.github/workflows/pages.yml`).

## Repo map

- `config/config.yaml`: seeds, paths, PSO/GA budgets, speed settings
- `src/`:
  - data, preprocess, pso, ga, models, evaluate, pipeline_a, pipeline_b, benchmark*, diagnostics;
  - profiling, speed_check, accuracy, ablation, final_model, explain, elliptic, site_data, report.
- `results/`: one JSON/MD per run, figures in `results/figures/`, caches in `results/cache/`
- `site/`: static demo website (GitHub Pages)
- `docs/`: report, findings, assumptions, questions, phase plans and summaries
- `tests/`: pytest
- `PLAN.md`: project plan and rules
- `contracts/`: placeholder; the on-chain layer (Phase 4) was dropped from scope on 2026-12-01

## SDG mapping

SDG 16, target 16.4: significantly reduce illicit financial flows.

## Reference

El-Attar, N.E.; Salama, M.H.; Abdelfattah, M.; Taha, S. An Optimized Framework for Detecting Suspicious Accounts in the Ethereum Blockchain Network. *Cryptography* 2025, 9, 63. https://doi.org/10.3390/cryptography9040063

## License

MIT; see [LICENSE](LICENSE).

## Acknowledgements

Development of this application was supported by Antigravity.
