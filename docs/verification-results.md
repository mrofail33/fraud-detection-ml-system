# Verification Results

## Evaluation correction

Previously, cross-validation included the full dataset and the saved model was chosen using test-set F1. The corrected command reserves the test split, restricts EDA and cross-validation to training rows, chooses the model by mean validation F1, and evaluates only that model plus a fixed baseline on the final test split.

A regression test in `tests/test_training_separation.py` checks that training and test indices are disjoint, only training rows enter cross-validation and EDA, and final evaluation receives only the selected model.

## Fresh synthetic demo run

Command: `python -m fraud_detection.train --use-sample --output-dir docs/verification/sample-run`

- Data source: 3,000 generated demo rows, not public credit-card transactions.
- Split: 2,400 training rows and 600 final-test rows, including 18 positive cases.
- Selection: training-only, stratified three-fold cross-validation, mean F1.
- Selected model: Logistic Regression (validation mean F1 0.8159).
- Final test: precision 0.8421, recall 0.8889, F1 0.8649, ROC-AUC 0.9953.
- Always-legitimate baseline: 0 recall and 0 F1, despite 0.9700 accuracy.

CSV/JSON evidence is checked in under `verification/sample-run/`. The command also creates local plots and a model artifact, which are not checked in. These synthetic results verify the workflow and do not establish real-world fraud performance.

The historical 284,807-row public-data run remains archived under `benchmark-results/`; the full public dataset has not been rerun with the corrected selection method in this update.
