# Demo website

Live: **https://rohpod.github.io/ethereum-suspicious-account-detection/**

A static page (HTML, CSS and plain JavaScript; no build step, no libraries, no server) in `site/`, deployed to GitHub Pages by `.github/workflows/pages.yml`. It is a research demo, not a fraud-detection service, and says so at the top.

## What it shows

1. **What is this?** A plain-English summary: the paper, the test-set leak (41% of the paper-style test set is synthetic), the token label proxy, and the leakage-safe Pipeline B.
2. **Results.**
   - Paper vs Pipeline A vs Pipeline B accuracy (GA-tuned), with the caveat that the test sets differ. There is a table view.
   - F1 with and without the token columns.
   - Key findings.
   - The Phase 2.4 ablation (dot plot with 95% intervals).
   - The Phase 2.3 accuracy variants (table with a verdict per model).
   - The Phase 2.2 speed-up per GA run.
3. **Try an account.** Pick one of the 1,803 test accounts by number, or filter by: model correct, false alarm, missed, truly suspicious or truly benign. For each account the page shows:
   - a risk-score gauge with the 0.5 threshold;
   - the model's verdict next to the dataset label;
   - a diverging bar chart of the five largest feature contributions, plus "other N features combined", with plain-English feature names and the account's raw values.

   The URL keeps the selection (`?account=42`).
4. **How it works:** the pipeline steps.
5. **Limitations**, then links to the repo and the paper (DOI 10.3390/cryptography9040063; it resolves to mdpi.com/2410-387X/9/4/63, checked 2026-12-01).

Every number comes from `site/data/*.json`, which `src/site_data.py` builds from committed result files. No result number is typed into the HTML.

## Data files (`site/data/`)

| File | Contents | Source |
|---|---|---|
| `summary.json` | headline numbers | the latest `results/phase2_0d_ladder_benchmark_*`, `phase2_3_accuracy_*`, `phase2_4_ablation_*`, `phase2_2_speed_check_*`, `phase1_8_benchmark_*` and `phase1_9_token_proxy_*` JSON files, plus the final-model refit |
| `accounts.json` | one record per test account (1,803) | `src.final_model.load_final_model` |
| `features.json` | plain-English label and description per column | `FEATURE_LABELS` in `src/site_data.py` (wording follows paper Table A2, with obvious slips fixed) |

Each account record contains:
- `id`: "Test account #0001", in test-set order;
- `score`: the predicted probability of suspicious;
- `verdict`: at the model's threshold, which is 0.5 for the final model (XGBoost V1, class weights);
- `truth` and `outcome` (correct, false_alarm or missed);
- `base`, `margin`, `top` and `rest`.

`top` holds the five largest contributions by absolute value. They come from XGBoost's native `Booster.predict(DMatrix, pred_contribs=True)` in log-odds. Each entry has the feature name, the account's raw (unscaled, 4 significant figures) value and the contribution. `rest` is the sum of the other contributions, so `base + sum(top) + rest = margin`, and `sigmoid(margin) = score`. Tests check both.

The demo model is the project's final model (Phase 2.3 variant V1, test F1 0.939). It differs from the headline row (V0, F1 0.950) because V1 won on inner-CV F1. The page states both numbers. The difference is within noise.

## Privacy choice

- **No Ethereum addresses are published.** The dataset is public, but showing real addresses next to a "suspicious" verdict on a public site could harm real people, including through the model's false alarms. Accounts get anonymous numbers in test-set order. Dataset row indices are not published either.
- **No full feature rows.** Only the five feature values behind each account's explanation are included.
- `write_json` refuses to write any file that contains an address-like string (`0x` followed by 40 hex characters). A test covers this.
- Remaining risk: the dataset is public, so someone could match the five published values back to a row in it. The page's Limitations section says so. To remove that risk, change `build_account_records` to publish contributions without values.

## Rebuild the data

From the repo root, with the dataset at `data/transaction_dataset.csv` and the committed PSO caches in `results/cache/`:

```bash
python -m src.site_data      # ~5 s; refits the final model and checks it reproduces Phase 2.3
pytest -q tests/test_site_data.py
```

After new result files are committed, rerun it. It always reads the newest file for each prefix. Then commit `site/data/`.

## Preview locally

```bash
cd site && python -m http.server 8000   # open http://localhost:8000
```

Opening `index.html` straight from disk will not work, because browsers block `fetch` of local files.

## Deploy

The workflow runs on pushes to `main` that touch `site/**` or the workflow file, and can be run by hand:

```bash
gh workflow run pages.yml
gh run watch
```

Pages is set to build type "workflow". This was set up once with `gh api -X POST repos/rohpod/ethereum-suspicious-account-detection/pages -f build_type=workflow`. The actions are pinned to major tags that were verified on 2026-12-01:
- `actions/checkout@v7`
- `actions/configure-pages@v6`
- `actions/upload-pages-artifact@v5`
- `actions/deploy-pages@v5`

## Checks done

- Rendered in headless Chrome at 1280 px and on phone widths (320 px and 390 px), with no horizontal scroll.
- Checked in light and dark mode.
- All pages and JSON files returned 200 from a local server.
