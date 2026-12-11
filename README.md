# Fraud Detection ML System

[![CI](https://github.com/mrofail33/fraud-detection-ml-system/actions/workflows/ci.yml/badge.svg)](https://github.com/mrofail33/fraud-detection-ml-system/actions/workflows/ci.yml)

A reusable scikit-learn pipeline for imbalanced credit-card fraud detection, with a prediction API, evaluation artifacts, and automated tests.

## Results

On the full public dataset (284,807 transactions, 492 frauds), with the model chosen by training-only cross-validation and scored once on a held-out 20%:

| On 56,962 held-out transactions (98 frauds) | Random Forest | Always "legitimate" |
| --- | --- | --- |
| Frauds caught | **84 of 98** (recall 0.857) | 0 of 98 |
| False alarms | 38 (precision 0.689) | 0 |
| F1 / ROC-AUC | 0.764 / 0.981 | 0 / 0.5 |
| Accuracy | 99.91% | **99.83%** |

The baseline's accuracy is the point: it is almost as "accurate" while catching nothing, so this project reports recall, precision and error counts instead. Confusion matrix:

| | Predicted legitimate | Predicted fraud |
| --- | --- | --- |
| **Actually legitimate** | 56,826 | 38 |
| **Actually fraud** | 14 | 84 |

Evidence and the exact command: [verification results](docs/verification-results.md).

## Evaluation workflow

1. Load CSV/OpenML data, or a clearly labeled synthetic demo dataset.
2. Reserve a stratified final test split before exploration or model comparison.
3. Explore training data and compare Logistic Regression, Random Forest, and Gradient Boosting using training-only, stratified three-fold cross-validation.
4. Choose the model with the highest mean validation F1.
5. Fit that model on training rows and evaluate it on the reserved test split, alongside a fixed always-legitimate baseline.
6. Export precision, recall, F1, ROC-AUC, confusion matrices, feature importance, and the saved model.

Median imputation and scaling are fitted inside model pipelines. A regression test checks that validation sees training rows only and final evaluation receives only the selected model.

## Quick start

```bash
python -m venv .venv
# Activate .venv for your shell.
pip install -e ".[dev]"    # includes httpx, which the API tests need
python -m fraud_detection.train --use-sample
pytest -q
uvicorn fraud_detection.api:app --reload
```

The demo uses generated data and is not a public-dataset benchmark. Outputs are written to `outputs/`. The API exposes `/health` and `/predict`; request amount/time must be nonnegative. Train first so the model artifact exists.

## Public dataset

The ULB/Worldline dataset contains 284,807 transactions and 492 fraud cases. Download [creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`, then run:

```bash
python -m fraud_detection.train --data-path data/creditcard.csv
# Alternative download:
python -m fraud_detection.train --download-openml
```

The public dataset contains anonymized PCA features. Meaningful real-data prediction requires those features; omitted features in the small demo API are filled with zero. The API is not a production fraud decision system.

## Results and reproducibility

New verification artifacts and their dataset source are documented in [verification results](docs/verification-results.md). Historical files in `docs/benchmark-results/` and `docs/demo-assets/sample-run/` predate the evaluation correction: they compared models on the test split and/or cross-validated the whole dataset. They are retained for provenance and must not be presented as untouched final-test results from the corrected workflow.

Accuracy alone is misleading when almost every transaction is legitimate. The fixed baseline can have high accuracy while detecting no fraud. Precision, recall, F1, and error counts reveal that failure.

## Packaging

Reusable modules live in `src/fraud_detection/`, tests in `tests/`, and CI in `.github/workflows/ci.yml`. The repository includes a Dockerfile and FastAPI prediction wrapper. Use only trusted saved-model files; joblib artifacts can execute code when loaded.

## Limitations

- One public dataset from 2013 European cardholders, with 28 anonymized PCA features. Results say nothing about other card portfolios or about features a real issuer would have.
- One fixed split and one random seed. Recall on 98 test frauds moves by about one point per fraud, so treat the numbers as approximate.
- Default decision threshold (0.5). No cost-weighted threshold tuning: the default stays 0.5, and a descriptive sweep in [`docs/threshold-sweep.md`](docs/threshold-sweep.md) shows the tradeoff (at 0.8: 7 false alarms and 22 misses; at 0.35: 90 false alarms and 11 misses). A real system would set it from the cost of each.
- The API is a demo wrapper, not a production fraud decision system, and loads joblib files that must be trusted.

## License

MIT. See [LICENSE](LICENSE).
