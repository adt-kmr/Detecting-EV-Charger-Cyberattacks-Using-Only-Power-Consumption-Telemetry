"""Descriptor-set ablation with the full pipeline (IF score + soft-voting ensemble):
our 24 descriptors vs. + window min/max (32) vs. notebook-01 set (mean/std/min/max, 20)
under the 1-min block and purged-block splits. Also exports the EVDetect benchmark
results as pgfplots tables. Writes overleaf/data/{extrema,bench_A,bench_B}.dat and
scripts/paper_numbers_extrema.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(ROOT))
from app.pipeline import DATA_PATH, SEED, SIGNALS, make_ensemble  # noqa: E402

raw = pd.read_csv(DATA_PATH)
raw["time"] = pd.to_datetime(raw["time"])
raw = raw.sort_values("time", kind="stable").reset_index(drop=True)
META = ["time", "State", "Attack", "Attack-Group", "Label", "interface"]


def build(kind):
    d = raw.copy()
    for c in SIGNALS:
        r = d[c].rolling(20)
        if kind in ("ours", "ours+ext"):
            d[c + "_delta"] = d[c].diff(); d[c + "_mean"] = r.mean(); d[c + "_std"] = r.std()
            d[c + "_skew"] = r.skew(); d[c + "_crest"] = d[c] / (d[c + "_mean"] + 1e-5)
        if kind == "ours+ext":
            d[c + "_min"] = r.min(); d[c + "_max"] = r.max()
        if kind == "nb01":
            d[c + "_mean"] = r.mean(); d[c + "_std"] = r.std(); d[c + "_min"] = r.min(); d[c + "_max"] = r.max()
    return d.dropna().reset_index(drop=True)


def splits(F):
    b = F["time"].dt.floor("min"); ub = b.unique()
    trb, _ = train_test_split(ub, test_size=0.2, random_state=SEED)
    mb = b.isin(trb).to_numpy()
    pos_te = np.flatnonzero(~mb); pos_tr = np.flatnonzero(mb); k = np.searchsorted(pos_te, pos_tr)
    dr = np.where(k < len(pos_te), pos_te[np.minimum(k, len(pos_te) - 1)] - pos_tr, 10**9)
    dl = np.where(k > 0, pos_tr - pos_te[np.maximum(k - 1, 0)], 10**9)
    mp = np.zeros(len(F), bool); mp[pos_tr[np.minimum(dl, dr) > 20]] = True
    return {"block": mb, "purged": mp}, ~mb


rows = []
for kind in ["ours", "ours+ext", "nb01"]:
    F = build(kind)
    cols = [c for c in F.columns if c not in META]
    S, te = splits(F)
    for sp, tr in S.items():
        iso = IsolationForest(contamination=0.10, random_state=SEED, n_jobs=-1).fit(F.loc[tr, SIGNALS])
        X = F[cols].assign(unsupervised_anomaly_score=iso.decision_function(F[SIGNALS]))
        y = (F["Label"] == "attack").astype(int).to_numpy()
        ens = make_ensemble().fit(X[tr], y[tr])
        yh = ens.predict(X[te])
        gl = sorted(F["Attack-Group"].unique()); gi = {g: i for i, g in enumerate(gl)}
        yg = F["Attack-Group"].map(gi).to_numpy()
        mc = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, objective="multi:softprob",
                           eval_metric="mlogloss", random_state=SEED, n_jobs=-1).fit(X[tr], yg[tr])
        mf = f1_score(yg[te], mc.predict_proba(X[te]).argmax(1), average="macro")
        r = {"features": kind, "n_features": len(cols) + 1, "split": sp, "ba": balanced_accuracy_score(y[te], yh),
             "far": float(yh[y[te] == 0].mean()), "macro_f1": mf}
        rows.append(r); print(r, flush=True)
d = pd.DataFrame(rows)
d.to_csv(ROOT / "overleaf" / "data" / "extrema.dat", sep=" ", index=False, float_format="%.5g")

# ---- benchmark tables for pgfplots
b = json.loads((ROOT / "benchmarks/evdetect/results/benchmark_results.json").read_text())
scen = [("binary", "full"), ("binary", "charging"), ("multiclass", "full"), ("multiclass", "charging")]
for proto, tag in [("evdetect", "A"), ("block", "B")]:
    out = []
    for i, (task, scope) in enumerate(scen):
        rr = {r["model"]: r["metrics"]["f1"] for r in b["runs"] if r["protocol"] == proto and r["task"] == task and r["scope"] == scope}
        best = max(("EVDetect RF", "EVDetect XGBoost"), key=lambda k: rr[k]["point"])
        row = {"i": i}
        for key, m in [("evd", best), ("raw", "Ours (raw features)"), ("full", "Ours (full pipeline)")]:
            f = rr[m]
            row[key], row[key + "_lo"], row[key + "_hi"] = f["point"], f["point"] - f["lo"], f["hi"] - f["point"]
        out.append(row)
    pd.DataFrame(out).to_csv(ROOT / "overleaf" / "data" / f"bench_{tag}.dat", sep=" ", index=False, float_format="%.4f")
(ROOT / "scripts" / "paper_numbers_extrema.json").write_text(json.dumps(rows, indent=1))
print(d)
