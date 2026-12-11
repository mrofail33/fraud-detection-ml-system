"""Show how the selected model's misses and false alarms trade off across thresholds.

This is descriptive only. It is scored on the held-out test split, so it must not
be used to pick a threshold for that split: the shipped model keeps the default 0.5.
Choosing a threshold properly needs a validation split carved from training data
and a cost for each miss and each false alarm.

    python scripts/threshold_sweep.py --data-path data/creditcard.csv \
        --model-path outputs/models/best_model.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.data import clean_target, load_dataset, make_train_test_split, select_features

THRESHOLDS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--model-path", default="outputs/models/best_model.joblib")
    args = parser.parse_args()

    df = clean_target(load_dataset(data_path=args.data_path))
    _, x_test, _, y_test = make_train_test_split(df, feature_columns=select_features(df))
    artifact = joblib.load(args.model_path)
    scores = artifact["model"].predict_proba(x_test[artifact["feature_columns"]])[:, 1]
    frauds = int(y_test.sum())

    print(f"Held-out split: {len(y_test):,} transactions, {frauds} frauds\n")
    print("| Threshold | Caught (TP) | Missed (FN) | False alarms (FP) | Precision | Recall |")
    print("| --- | --- | --- | --- | --- | --- |")
    for threshold in THRESHOLDS:
        flagged = scores >= threshold
        tp = int((flagged & (y_test == 1)).sum())
        fp = int((flagged & (y_test == 0)).sum())
        print(f"| {threshold:.2f} | {tp} | {frauds - tp} | {fp} | {tp / (tp + fp):.3f} | {tp / frauds:.3f} |")


if __name__ == "__main__":
    main()
