# Transaction replay and model evaluation

AI-assisted portfolio extension, isolated from the original application.

## Architecture and scope

Synthetic transactions -> SQLite validation, deduplication and quarantine -> chronological holdout -> balanced logistic regression and drift metric. Results are generated from synthetic data, not actual fraud detection performance. Repeat ingestion verifies idempotence. Alert thresholds, streaming infrastructure and online serving remain future work.

## Reproduce locally

Python 3.11+ in an isolated environment. Install with `python -m pip install -r requirements.txt`. 

```sh
python lab.py
python -m unittest -v
```

See the checked-in results and test results for the local run. No live services were created.

## Interview exercise

Run the tests, explain each data flow and failure case, then modify a rule or metric, add a test and explain the limitations before representing the project as a demonstrated skill.
