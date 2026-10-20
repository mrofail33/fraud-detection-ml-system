# Fraud Detection ML System

[![CI](https://github.com/mrofail33/fraud-detection-ml-system/actions/workflows/ci.yml/badge.svg)](https://github.com/mrofail33/fraud-detection-ml-system/actions/workflows/ci.yml)

A reusable scikit-learn pipeline for imbalanced credit-card fraud detection, with a prediction API, evaluation artifacts, and automated tests.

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
pip install -r requirements.txt
pip install -e .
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
