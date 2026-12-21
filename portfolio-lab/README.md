# Restarting a transaction feed after a partial write

[Replay evidence](recovery.json) · [Tests](verification.txt) · [Original public model results](../docs/verification-results.md)

Run in Python 3.12 with pip install -r requirements.txt, then run python replay.py and python -m unittest discover -v. No external services are contacted. The AI-assisted ETL exercise uses synthetic data.

## Failure drill

A simulated interruption occurs after batch three commits its rows but before its checkpoint is written. Resume against the same database. Two completed batches are skipped, the third is safely repeated, and three more are loaded. Repeating the job again leaves six checkpoints and 1,800 distinct transactions. The demo uses an in-memory database and an injected exception. Use an explicit local database connection to exercise a persistent store. This design assumes one writer, immutable ordered input and a fresh database per feed. Snapshots contain full synthetic rows and are unsuitable for sensitive data.

## Exceptions desk

Match execution IDs in both directions with SQL. Compare amounts in cents. Production feeds should use fixed-point amounts from ingestion.

| ID | Observation | Review before resolving |
|---|---|---|
| 9 | No clearing row | Check the reporting window and clearing acknowledgment. |
| 15 | One-cent difference | Compare the original fill, rounding rules and fees. |
| 2001 | No execution row | Verify account, upstream delivery and source batch. |

Quarantine exceptions until the source is confirmed. Preserve originals, document the correction, replay on a separate copy and verify the exception count. Never issue a replacement trade from this report.

## Model evidence

The synthetic logistic regression uses the last 540 ordered IDs for evaluation. Separately, the prior public test set had 84 true positives, 14 false negatives and 38 false positives. The report computes 95% Wilson intervals around recall and precision from those counts. It does not refit the public model. The intervals assume independent examples and omit drift and model-selection uncertainty.
