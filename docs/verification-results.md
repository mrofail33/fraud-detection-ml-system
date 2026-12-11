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

## Full public dataset run (corrected method)

Command: `python -m fraud_detection.train --data-path data/creditcard.csv --output-dir docs/verification/public-run`

- Data source: the ULB/Worldline credit-card dataset, 284,807 transactions and 492 frauds (`creditcard.csv`, SHA-256 `76274b69…98551a89`, full hash in `training_summary.json`).
- Split: 227,845 training rows and 56,962 final-test rows, including 98 frauds (0.17%).
- Selection: training-only, stratified three-fold cross-validation, mean F1. Random Forest 0.807, Gradient Boosting 0.640, Logistic Regression 0.114.
- Selected model: Random Forest. Unlike the synthetic run, logistic regression scored high recall (0.91) but very low precision (0.06) in validation.
- Final test: precision 0.6885, recall 0.8571, F1 0.7636, ROC-AUC 0.9809.
- Confusion matrix: 84 frauds caught, 14 missed, 38 legitimate transactions flagged, 56,826 passed.
- Always-legitimate baseline: 99.83% accuracy, 0 frauds caught.

CSV/JSON evidence is under `verification/public-run/`. The model artifact and plots are not checked in. Run time was about 4 minutes on a 4-core Linux machine.

The historical public-data run archived under `benchmark-results/` predates the correction and is superseded by this one.
