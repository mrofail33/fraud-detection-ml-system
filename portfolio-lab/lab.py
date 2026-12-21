"""Replay synthetic transaction batches with idempotent ingestion and drift monitoring."""
import sqlite3, math, random, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score,recall_score,average_precision_score
def fixture(n=1800, seed=42):
    rng=random.Random(seed)
    rows=[]
    for i in range(n):
        amount=round(rng.expovariate(1/90),2); velocity=rng.randrange(12); cross=rng.randrange(2)
        p=1/(1+math.exp(-(-5+0.007*amount+.28*velocity+.6*cross)))
        rows.append((i,amount,velocity,cross,int(rng.random()<p)))
    return rows
def ingest(db, rows):
    db.execute('CREATE TABLE IF NOT EXISTS tx(id INTEGER PRIMARY KEY,amount REAL,velocity INTEGER,cross INTEGER,label INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS rejects(id INTEGER,reason TEXT, UNIQUE(id,reason))')
    with db:
        for i,a,v,c,y in rows:
            if not (isinstance(i,int) and math.isfinite(a) and a>=0 and isinstance(v,int) and v>=0 and c in (0,1) and y in (0,1)):
                db.execute('INSERT OR IGNORE INTO rejects VALUES (?,?)',(i,'invalid transaction')); continue
            previous=db.execute('SELECT * FROM tx WHERE id=?',(i,)).fetchone()
            if previous is not None and tuple(previous)!=(i,a,v,c,y):
                db.execute('INSERT OR IGNORE INTO rejects VALUES (?,?)',(i,'conflicting duplicate')); continue
            db.execute('INSERT OR IGNORE INTO tx VALUES (?,?,?,?,?)',(i,a,v,c,y))
def evaluate(db):
    rows=db.execute('SELECT * FROM tx ORDER BY id').fetchall(); split=int(len(rows)*.7)
    fit,test=rows[:split],rows[split:]
    model=LogisticRegression(class_weight='balanced',max_iter=2000).fit([r[1:4] for r in fit],[r[4] for r in fit])
    probs=model.predict_proba([r[1:4] for r in test])[:,1]; actual=[r[4] for r in test]
    pred=probs>=.5
    mean=lambda data:sum(r[1] for r in data)/len(data)
    return dict(train=len(fit),holdout=len(test),precision=float(precision_score(actual,pred,zero_division=0)),recall=float(recall_score(actual,pred,zero_division=0)),average_precision=float(average_precision_score(actual,probs)),base_rate=sum(actual)/len(actual),amount_mean_shift_pct=100*(mean(test)-mean(fit))/mean(fit))
if __name__=='__main__':
    db=sqlite3.connect(':memory:'); rows=fixture(); ingest(db,rows); ingest(db,rows); ingest(db,[(2000,-1,1,0,0)]); print(json.dumps({'accepted':db.execute('select count(*) from tx').fetchone()[0],'rejected':db.execute('select count(*) from rejects').fetchone()[0],**evaluate(db)},indent=2))
