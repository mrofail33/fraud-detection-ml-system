import unittest, sqlite3
from replay import demo, interval, fixture, run_batches, reconcile, InterruptedBatch


class Restart(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.rows = fixture(650)

    def tearDown(self):
        self.db.close()

    def test_resume(self):
        with self.assertRaises(InterruptedBatch):
            run_batches(self.db, self.rows, 300)
        run_batches(self.db, self.rows)
        self.assertEqual(self.db.execute("select count(*) from tx").fetchone()[0], 650)

    def test_changed(self):
        run_batches(self.db, self.rows)
        with self.assertRaises(ValueError):
            run_batches(self.db, self.rows[::-1])

    def test_reconcile(self):
        self.assertEqual(
            demo()["synthetic_exceptions"],
            [
                (9, "missing clearing"),
                (15, "amount mismatch"),
                (2001, "missing execution"),
            ],
        )

    def test_balance(self):
        run_batches(self.db, self.rows)
        self.assertEqual(
            reconcile(self.db, [(i, round(a * 100)) for i, a, *_ in self.rows]), []
        )

    def test_duplicate_clearing(self):
        run_batches(self.db, self.rows)
        with self.assertRaises(sqlite3.IntegrityError):
            reconcile(self.db, [(1, 99), (1, 98)])

    def test_interval(self):
        self.assertAlmostEqual(interval(5, 10)[0], 0.2366, places=4)

    def test_final(self):
        r = demo()
        self.assertEqual(
            (r["rows_before_restart"], r["final_rows"], r["checkpoints"]),
            (900, 1800, 6),
        )
