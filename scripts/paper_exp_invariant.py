"""Gain-invariant descriptor variant. A multiplicative calibration error x -> (1+d)x leaves
crest, skew, coefficient of variation and relative jumps unchanged, so a detector built only
on them is drift-proof by construction. We measure what that costs and buys:
block split (BA, macro-F1, FAR), gain drift, sensor noise and leave-one-session-out.
Writes overleaf/data/inv_drift.dat, inv_loso.dat and scripts/paper_numbers_invariant.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.pipeline import DATA_PATH, SEED, SIGNALS, make_ensemble  # noqa: E402

raw = pd.read_csv(DATA_PATH)
raw["time"] = pd.to_datetime(raw["time"])
raw = raw.sort_values("time", kind="stable").reset_index(drop=True)
raw["session"] = ((raw["Attack"] != raw["Attack"].shift()) | (raw["State"] != raw["State"].shift())).cumsum() - 1
META = ["time", "State", "Attack", "Attack-Group", "Label", "interface", "session"]
W = 20


def inv(df):
    d = df.copy()
    for c in SIGNALS:
        r = d[c].rolling(W)
        m, s = r.mean(), r.std()
        d[c + "_rdelta"] = d[c].diff() / (m + 1e-5)
        d[c + "_cv"] = s / (m + 1e-5)
        d[c + "_skew"] = r.skew()
        d[c + "_crest"] = d[c] / (m + 1e-5)
        d[c + "_range"] = (r.max() - r.min()) / (m + 1e-5)
    keep = [c for c in d.columns if c not in SIGNALS]
    return d[keep].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


F = inv(raw)
cols = [c for c in F.columns if c not in META]
y = (F["Label"] == "attack").astype(int).to_numpy()
b = F["time"].dt.floor("min"); ub = b.unique()
trb, _ = train_test_split(ub, test_size=0.2, random_state=SEED)
tr = b.isin(trb).to_numpy(); te = ~tr
ens = make_ensemble().fit(F.loc[tr, cols], y[tr])
gl = sorted(F["Attack-Group"].unique()); gi = {g: i for i, g in enumerate(gl)}
yg = F["Attack-Group"].map(gi).to_numpy()
mc = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, objective="multi:softprob",
                   eval_metric="mlogloss", random_state=SEED, n_jobs=-1).fit(F.loc[tr, cols], yg[tr])
yh = ens.predict(F.loc[te, cols])
NUM = {"block": {"ba": balanced_accuracy_score(y[te], yh), "far": float(yh[y[te] == 0].mean()),
                 "recall": float(yh[y[te] == 1].mean()),
                 "macro_f1": f1_score(yg[te], mc.predict_proba(F.loc[te, cols]).argmax(1), average="macro"),
                 "n_features": len(cols)}}
print(NUM, flush=True)
test_min = set(b[te].unique())


def ev(R):
    G = inv(R)
    m = G["time"].dt.floor("min").isin(test_min).to_numpy()
    yy = (G.loc[m, "Label"] == "attack").astype(int).to_numpy()
    p = ens.predict(G.loc[m, cols])
    return {"ba": balanced_accuracy_score(yy, p), "far": float(p[yy == 0].mean())}


drift = []
for dd in [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2]:
    R = raw.copy(); R[SIGNALS] = R[SIGNALS] * (1 + dd / 100)
    r = ev(R); r["x"] = dd; drift.append(r); print("drift", r, flush=True)
noise = []
sd = raw[SIGNALS].std()
for a in [0, 0.02, 0.05, 0.1]:
    rng = np.random.default_rng(100)
    R = raw.copy()
    for c in SIGNALS:
        R[c] = R[c] + rng.normal(0, a * sd[c], len(R))
    r = ev(R); r["x"] = a * 100; noise.append(r); print("noise", r, flush=True)
NUM["drift"], NUM["noise"] = drift, noise
pd.DataFrame(drift)[["x", "ba", "far"]].to_csv(ROOT / "overleaf/data/inv_drift.dat", sep=" ", index=False, float_format="%.5g")

loso = []
for sid in sorted(F["session"].unique()):
    tem = (F["session"] == sid).to_numpy()
    pos_te = np.flatnonzero(tem)
    trm = ~tem
    trm[max(0, pos_te[0] - W): pos_te[0]] = False
    trm[pos_te[-1] + 1: pos_te[-1] + 1 + W] = False
    m = make_ensemble().fit(F.loc[trm, cols], y[trm])
    rate = float((m.predict_proba(F.loc[tem, cols])[:, 1] >= 0.5).mean())
    loso.append({"session": int(sid), "attack": F.loc[tem, "Attack"].iat[0], "state": F.loc[tem, "State"].iat[0],
                 "alarm_rate": rate})
    print("loso", loso[-1], flush=True)
NUM["loso"] = loso
pd.DataFrame(loso).to_csv(ROOT / "overleaf/data/inv_loso.dat", sep=" ", index=False, float_format="%.5g")
(ROOT / "scripts" / "paper_numbers_invariant.json").write_text(json.dumps(NUM, indent=1, default=float))
