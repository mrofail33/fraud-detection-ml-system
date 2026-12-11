# Threshold sweep

How the selected random forest's catches, misses and false alarms move as the decision threshold changes. Produced by `scripts/threshold_sweep.py` from the full public dataset and the model trained by `python -m fraud_detection.train --data-path data/creditcard.csv`, run 2026-12-11.

Held-out split: 56,962 transactions, 98 frauds

| Threshold | Caught (TP) | Missed (FN) | False alarms (FP) | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 89 | 9 | 1398 | 0.060 | 0.908 |
| 0.20 | 88 | 10 | 309 | 0.222 | 0.898 |
| 0.30 | 88 | 10 | 128 | 0.407 | 0.898 |
| 0.35 | 87 | 11 | 90 | 0.492 | 0.888 |
| 0.40 | 86 | 12 | 68 | 0.558 | 0.878 |
| 0.50 | 84 | 14 | 38 | 0.689 | 0.857 |
| 0.60 | 78 | 20 | 24 | 0.765 | 0.796 |
| 0.70 | 77 | 21 | 16 | 0.828 | 0.786 |
| 0.80 | 76 | 22 | 7 | 0.916 | 0.776 |

**Descriptive only.** These rows are scored on the held-out test split, so they show the shape of the tradeoff but must not be used to choose a threshold for that same split. The shipped model keeps the default 0.5. Choosing a threshold properly needs a validation split carved from training data and a cost for each miss and each false alarm.

Reading it: lowering the threshold from 0.5 to 0.35 catches 3 more frauds for 52 more false alarms; raising it to 0.8 cuts false alarms from 38 to 7 and misses 8 more frauds.
