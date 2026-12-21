import unittest, sqlite3
from lab import fixture,ingest,evaluate
class Tests(unittest.TestCase):
    def setUp(self): self.db=sqlite3.connect(':memory:')
    def tearDown(self): self.db.close()
    def test_replay(self):
        rows=fixture(100); ingest(self.db,rows); ingest(self.db,rows); self.assertEqual(self.db.execute('select count(*) from tx').fetchone()[0],100)
    def test_invalid(self):
        ingest(self.db,[(1,-1,2,0,0),(2,1,3,0,9)]);self.assertEqual(self.db.execute('select count(*) from rejects').fetchone()[0],2)
    def test_conflicts(self):
        ingest(self.db,[(1,50,2,0,0),(1,60,2,0,0)]);self.assertEqual(self.db.execute('select amount from tx').fetchone()[0],50);self.assertEqual(self.db.execute('select count(*) from rejects').fetchone()[0],1)
    def test_eval(self):
        ingest(self.db,fixture()); r=evaluate(self.db); self.assertEqual(r['holdout'],540); self.assertTrue(0<=r['precision']<=1);self.assertTrue(0<=r['recall']<=1)
