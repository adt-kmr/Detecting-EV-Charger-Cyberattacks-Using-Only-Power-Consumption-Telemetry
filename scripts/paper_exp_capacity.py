"""Leakage vs. model capacity: notebook-01 baseline (rolling mean/std/max/min, XGBoost 300x depth 6)
and our pipeline's XGBoost at increasing capacity, under random / block / purged-block splits.
Writes overleaf/data/capacity.dat and scripts/paper_numbers_capacity.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from app.pipeline import DATA_PATH, SIGNALS, SEED
sys.argv = [sys.argv[0]]
raw = pd.read_csv(DATA_PATH); raw["time"] = pd.to_datetime(raw["time"])
raw = raw.sort_values("time", kind="stable").reset_index(drop=True)

def nb01(df):
    d = df.copy()
    for c in SIGNALS:
        r = d[c].rolling(20)
        d[c+"_mean"], d[c+"_std"], d[c+"_max"], d[c+"_min"] = r.mean(), r.std(), r.max(), r.min()
    return d.dropna().reset_index(drop=True)

def ours(df):
    d = df.copy()
    for c in SIGNALS:
        r = d[c].rolling(20)
        d[c+"_delta"] = d[c].diff(); d[c+"_mean"] = r.mean(); d[c+"_std"] = r.std(); d[c+"_skew"] = r.skew()
        d[c+"_crest"] = d[c] / (d[c+"_mean"] + 1e-5)
    return d.dropna().reset_index(drop=True)

META = ["time", "State", "Attack", "Attack-Group", "Label", "interface"]
def masks(F):
    idx = np.arange(len(F)); tr, _ = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=F["Label"])
    mr = np.zeros(len(F), bool); mr[tr] = True
    b = F["time"].dt.floor("min"); ub = b.unique(); trb, _ = train_test_split(ub, test_size=0.2, random_state=SEED)
    mb = b.isin(trb).to_numpy()
    pos_te = np.flatnonzero(~mb); pos_tr = np.flatnonzero(mb); k = np.searchsorted(pos_te, pos_tr)
    dr = np.where(k < len(pos_te), pos_te[np.minimum(k, len(pos_te)-1)] - pos_tr, 10**9)
    dl = np.where(k > 0, pos_tr - pos_te[np.maximum(k-1, 0)], 10**9)
    mp = np.zeros(len(F), bool); mp[pos_tr[np.minimum(dl, dr) > 20]] = True
    return {"random": (mr, ~mr), "block": (mb, ~mb), "purged": (mp, ~mb)}

rows = []
for fname, F in [("nb01", nb01(raw)), ("ours", ours(raw))]:
    X = F[[c for c in F.columns if c not in META]]; y = (F["Label"] == "attack").astype(int).to_numpy()
    M = masks(F)
    for depth, n in [(3, 100), (5, 100), (6, 300), (10, 500)]:
        for split, (tr, te) in M.items():
            kw = dict(subsample=0.8, colsample_bytree=0.8) if fname == "nb01" else {}
            m = XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, eval_metric="logloss",
                              random_state=SEED, n_jobs=-1, **kw).fit(X[tr], y[tr])
            yh = m.predict(X[te])
            r = {"features": fname, "depth": depth, "trees": n, "split": split,
                 "acc": float((yh == y[te]).mean()), "ba": balanced_accuracy_score(y[te], yh)}
            rows.append(r); print(r, flush=True)
d = pd.DataFrame(rows)
(ROOT / "scripts" / "paper_numbers_capacity.json").write_text(json.dumps(rows, indent=1))
p = d.pivot_table(index=["features", "depth", "trees"], columns="split", values="ba").reset_index()
p.to_csv(ROOT / "overleaf" / "data" / "capacity.dat", sep=" ", index=False, float_format="%.5g")
print(p)
