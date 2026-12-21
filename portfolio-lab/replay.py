"""Restartable local ETL, exception reconciliation and model evaluation."""

import json
import sqlite3
from statistics import NormalDist
from lab import fixture, ingest, evaluate


class InterruptedBatch(Exception):
    pass


def run_batches(db, rows, interrupt=None):
    db.execute(
        "CREATE TABLE IF NOT EXISTS checkpoint (batch INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
    )
    for start in range(0, len(rows), 300):
        group = rows[start : start + 300]
        snapshot = json.dumps(group, separators=(",", ":"), allow_nan=False)
        with db:
            done = db.execute(
                "SELECT payload FROM checkpoint WHERE batch=?", (start,)
            ).fetchone()
            if done:
                if done[0] != snapshot:
                    raise ValueError("changed batch requires review")
                continue
            # ingest() owns the transaction. Replaying a committed group before its
            # checkpoint is safe because tx has a stable primary key.
            ingest(db, group)
            if start == interrupt:
                raise InterruptedBatch(start)
            db.execute("INSERT INTO checkpoint VALUES(?,?)", (start, snapshot))


def reconcile(db, clearing):
    db.execute(
        "CREATE TEMP TABLE IF NOT EXISTS clearing(id INTEGER PRIMARY KEY,cents INTEGER NOT NULL)"
    )
    with db:
        db.execute("DELETE FROM clearing")
        db.executemany("INSERT INTO clearing VALUES (?,?)", clearing)
    return db.execute("""
      SELECT t.id,CASE WHEN c.id IS NULL THEN 'missing clearing'
                       ELSE 'amount mismatch' END AS reason
      FROM tx t LEFT JOIN clearing c USING(id)
      WHERE c.id IS NULL OR CAST(ROUND(t.amount*100) AS INTEGER) != c.cents
      UNION ALL
      SELECT c.id,'missing execution' FROM clearing c LEFT JOIN tx t USING(id)
      WHERE t.id IS NULL ORDER BY 1""").fetchall()


def interval(success, total):
    # Wilson score interval for a binomial proportion with an independent-trial assumption.
    z = NormalDist().inv_cdf(0.975)
    p = success / total
    center = p + z * z / (2 * total)
    width = z * (p * (1 - p) / total + z * z / (4 * total**2)) ** 0.5
    return [round((center + sign * width) / (1 + z * z / total), 4) for sign in (-1, 1)]


def demo():
    db = sqlite3.connect(":memory:")
    rows = fixture()
    try:
        run_batches(db, rows, interrupt=600)
    except InterruptedBatch:
        before = db.execute("SELECT COUNT(*) FROM tx").fetchone()[0]
    run_batches(db, rows)
    run_batches(db, rows)
    clearing = [
        (i, round(amount * 100) + int(i == 15)) for i, amount, *_ in rows if i != 9
    ] + [(2001, 900)]
    breaks = reconcile(db, clearing)
    return dict(
        rows_before_restart=before,
        final_rows=db.execute("SELECT COUNT(*) FROM tx").fetchone()[0],
        checkpoints=db.execute("SELECT COUNT(*) FROM checkpoint").fetchone()[0],
        synthetic_exceptions=breaks,
        simulated_model=evaluate(db),
        previous_public_test_set={
            "recall_95": interval(84, 98),
            "precision_95": interval(84, 122),
        },
    )


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
