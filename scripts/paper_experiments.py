"""
All experiments behind the paper's figures and tables (overleaf/main.tex).

Run from the repository root (needs data/raw/EVSE-B-PowerCombined.csv):
    python scripts/paper_experiments.py
Writes plain-text tables to overleaf/data/*.dat (read by pgfplots inside the
LaTeX source, so every figure is drawn from these measured numbers) and a
summary to scripts/paper_numbers_v2.json.

Experiments
  1. protocols      random rows / 1-min blocks / purged blocks / within-session
                    forward / chronological, with block-bootstrap CIs
  2. loso           leave-one-session-out (unseen-session detection)
  3. window         window length W in {5..120}, block and purged-block split
  4. blocksize      block length 1..60 min (purged)
  5. robustness     sensor noise, gain drift, missing readings, decimation
  6. operational    ROC / PR, persistence filtering, spliced-onset detection delay
  7. shap           global, dependence and local TreeSHAP
  8. traces         real 150-s current and bus-voltage traces per attack type
  9. latency        per-sample latency, throughput, model size
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.pipeline import DATA_PATH, SEED, SIGNALS, make_ensemble  # noqa: E402

OUT = ROOT / "overleaf" / "data"
OUT.mkdir(parents=True, exist_ok=True)
NUM: dict = {}
T0 = time.time()
GROUPS = ["DoS", "host-attack", "none", "recon"]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def write(name, df: pd.DataFrame, fmt="%.5g"):
    df.to_csv(OUT / f"{name}.dat", sep=" ", index=False, float_format=fmt)


# --------------------------------------------------------------------- data
raw = pd.read_csv(DATA_PATH)
raw["time"] = pd.to_datetime(raw["time"])
raw = raw.sort_values("time", kind="stable").reset_index(drop=True)
raw["session"] = ((raw["Attack"] != raw["Attack"].shift()) | (raw["State"] != raw["State"].shift())).cumsum() - 1
raw["rid"] = np.arange(len(raw))
META = ["time", "State", "Attack", "Attack-Group", "Label", "interface", "session", "rid"]


def feats(df: pd.DataFrame, W: int = 20) -> pd.DataFrame:
    """Same transient descriptors as app/pipeline.engineer, for any window W."""
    out = df.copy()
    for c in SIGNALS:
        r = out[c].rolling(W)
        out[f"{c}_delta"] = out[c].diff()
        out[f"{c}_mean"] = r.mean()
        out[f"{c}_std"] = r.std()
        out[f"{c}_skew"] = r.skew()
        out[f"{c}_crest"] = out[c] / (out[f"{c}_mean"] + 1e-5)
    fc = [c for c in out.columns if c not in META]
    return out.dropna(subset=fc).reset_index(drop=True)


def fcols(F):
    return [c for c in F.columns if c not in META]


def block_mask(F, minutes=1, seed=SEED):
    b = F["time"].dt.floor(f"{minutes}min")
    ub = b.unique()
    tr_b, _ = train_test_split(ub, test_size=0.2, random_state=seed)
    return b.isin(tr_b).to_numpy()


def purge(train_mask, gap):
    """Drop training rows whose position is within `gap` samples of any test row."""
    if gap <= 0:
        return train_mask
    pos_te = np.flatnonzero(~train_mask)
    pos_tr = np.flatnonzero(train_mask)
    k = np.searchsorted(pos_te, pos_tr)
    d_right = np.where(k < len(pos_te), pos_te[np.minimum(k, len(pos_te) - 1)] - pos_tr, 10**9)
    d_left = np.where(k > 0, pos_tr - pos_te[np.maximum(k - 1, 0)], 10**9)
    keep = np.minimum(d_left, d_right) > gap
    m = np.zeros_like(train_mask)
    m[pos_tr[keep]] = True
    return m


def fit(F, trm, multi=True, iso=True, cols=None, model="ens"):
    tr = F[trm]
    cols = list(cols or fcols(F))
    m = {"cols": cols}
    if iso:
        m["iso"] = IsolationForest(contamination=0.10, random_state=SEED, n_jobs=-1).fit(tr[SIGNALS])
        cols = cols + ["unsupervised_anomaly_score"]
        m["cols"] = cols
    X = tr[m["cols"][:-1]].assign(unsupervised_anomaly_score=m["iso"].decision_function(tr[SIGNALS])) if iso else tr[cols]
    y = (tr["Label"] == "attack").astype(int).to_numpy()
    if model == "ens":
        m["bin"] = make_ensemble().fit(X, y)
    else:
        m["bin"] = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, eval_metric="logloss",
                                 random_state=SEED, n_jobs=-1).fit(X, y)
    if multi:
        present = sorted(tr["Attack-Group"].unique())
        m["gmap"] = present
        yg = tr["Attack-Group"].map({g: i for i, g in enumerate(present)}).to_numpy()
        m["multi"] = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05,
                                   objective="multi:softprob", eval_metric="mlogloss",
                                   random_state=SEED, n_jobs=-1).fit(X, yg)
    return m


def X_of(m, D):
    if "iso" in m:
        return D[m["cols"][:-1]].assign(unsupervised_anomaly_score=m["iso"].decision_function(D[SIGNALS]))
    return D[m["cols"]]


def score(m, D):
    X = X_of(m, D)
    out = {"p": m["bin"].predict_proba(X)[:, 1], "y": (D["Label"] == "attack").astype(int).to_numpy(),
           "g": D["Attack-Group"].to_numpy(), "minute": D["time"].dt.floor("min").to_numpy()}
    if "multi" in m:
        out["gp"] = np.array(m["gmap"])[m["multi"].predict_proba(X).argmax(1)]
    return out


def metrics(s, thr=0.5):
    yh = (s["p"] >= thr).astype(int)
    y = s["y"]
    r = {}
    if len(np.unique(y)) == 2:
        r["ba"] = balanced_accuracy_score(y, yh)
        r["far"] = float(yh[y == 0].mean())
        r["auc"] = roc_auc_score(y, s["p"])
    r["recall"] = float(yh[y == 1].mean()) if (y == 1).any() else None
    r["f1_att"] = f1_score(y, yh, zero_division=0) if (y == 1).any() else None
    if "gp" in s:
        present = sorted(set(s["g"]))
        r["macro_f1"] = f1_score(s["g"], s["gp"], labels=present, average="macro", zero_division=0)
    return r


def block_ci(s, reps=1000, seed=SEED):
    """Percentile block bootstrap over test minutes for BA and 4-group macro-F1."""
    rng = np.random.default_rng(seed)
    yh = (s["p"] >= 0.5).astype(int)
    mins, inv = np.unique(s["minute"], return_inverse=True)
    nb = len(mins)
    cb = np.zeros((nb, 2, 2))
    np.add.at(cb, (inv, s["y"], yh), 1)
    cg = None
    if "gp" in s:
        gi = {g: i for i, g in enumerate(GROUPS)}
        cg = np.zeros((nb, 4, 4))
        np.add.at(cg, (inv, [gi[g] for g in s["g"]], [gi[g] for g in s["gp"]]), 1)
    ba, mf = [], []
    for _ in range(reps):
        idx = rng.integers(0, nb, nb)
        c = cb[idx].sum(0)
        if c[0].sum() and c[1].sum():
            ba.append(0.5 * (c[0, 0] / c[0].sum() + c[1, 1] / c[1].sum()))
        if cg is not None:
            c = cg[idx].sum(0)
            pres = c.sum(1) > 0
            tp = np.diag(c)
            f = 2 * tp / np.maximum(c.sum(0) + c.sum(1), 1)
            mf.append(f[pres].mean())
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
    return {"ba_ci": q(ba), "macro_f1_ci": q(mf)}


F20 = feats(raw, 20)
log("features", len(F20))

# ============================================================ 1. protocols
prot = {}
masks = {}
idx = np.arange(len(F20))
tr_i, _ = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=F20["Label"])
m_rand = np.zeros(len(F20), bool); m_rand[tr_i] = True
masks["random"] = m_rand
masks["block"] = block_mask(F20, 1)
masks["purged"] = purge(masks["block"], 20)
# within-session forward: first 80% of each session trains, last 20% tests
pos_in = F20.groupby("session").cumcount() / F20.groupby("session")["rid"].transform("size")
m_ws = (pos_in < 0.8).to_numpy()
masks["session_fwd"] = purge(m_ws, 20)
m_ch = np.zeros(len(F20), bool); m_ch[: int(0.8 * len(F20))] = True
masks["chrono"] = m_ch
test_masks = {"random": ~m_rand, "block": ~masks["block"], "purged": ~masks["block"],
              "session_fwd": ~m_ws, "chrono": ~m_ch}
models = {}
scores = {}
for k in ["random", "block", "purged", "session_fwd", "chrono"]:
    t = time.time()
    m = fit(F20, masks[k])
    s = score(m, F20[test_masks[k]])
    r = metrics(s)
    if k != "random":
        r.update(block_ci(s))
    r.update(n_train=int(masks[k].sum()), n_test=int(test_masks[k].sum()), fit_s=round(time.time() - t, 1))
    prot[k] = r
    models[k], scores[k] = m, s
    log("protocol", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
NUM["protocols"] = prot
# per-class group recall for within-session forward (the new protocol)
s = scores["session_fwd"]
NUM["session_fwd_group_recall"] = {g: float((s["gp"][s["g"] == g] == g).mean()) for g in GROUPS}
NUM["session_fwd_attack_recall"] = {a: float((s["p"][F20[test_masks["session_fwd"]]["Attack"].to_numpy() == a] >= .5).mean())
                                    for a in F20["Attack"].unique()}

# strip diagram data for the protocol figure: one cell per minute along the timeline
mins = F20["time"].dt.floor("min")
um = mins.unique()
strip = pd.DataFrame({"minute": np.arange(len(um))})
for k in ["random", "block", "purged", "session_fwd", "chrono"]:
    te = pd.Series(test_masks[k]).groupby(mins.values).mean().reindex(um).to_numpy()
    tr = pd.Series(masks[k]).groupby(mins.values).mean().reindex(um).to_numpy()
    strip[k] = np.where(te > 0.5, 2, np.where(tr > 0.5, 1, 0))  # 2 test, 1 train, 0 purged/unused
    if k == "random":
        strip[k] = np.where(te > 0, 3, 1)  # 3 = mixed (every minute contributes to both)
strip["session"] = F20.groupby(mins.values)["session"].first().reindex(um).to_numpy()
NUM["strip_minutes"] = int(len(um))

# ============================================================ 2. LOSO
loso = []
sess = F20.groupby("session").agg(attack=("Attack", "first"), state=("State", "first"), n=("rid", "size"))
for sid, row in sess.iterrows():
    tem = (F20["session"] == sid).to_numpy()
    trm = purge(~tem, 20)
    m = fit(F20, trm, multi=False)
    s = score(m, F20[tem])
    det = float((s["p"] >= 0.5).mean())
    loso.append({"session": int(sid), "attack": row.attack, "state": row.state, "n": int(row.n),
                 "alarm_rate": det, "mean_p": float(s["p"].mean())})
    log("loso", row.attack, row.state, round(det, 3))
NUM["loso"] = loso
write("loso", pd.DataFrame(loso)[["session", "attack", "state", "n", "alarm_rate", "mean_p"]])

# ============================================================ 3. window sweep
win = []
for W in [5, 10, 20, 40, 60, 120]:
    F = feats(raw, W)
    bm = block_mask(F, 1)
    for variant, trm in [("block", bm), ("purged", purge(bm, W))]:
        m = fit(F, trm)
        r = metrics(score(m, F[~bm]))
        win.append({"W": W, "variant": variant, "ba": r["ba"], "macro_f1": r["macro_f1"], "far": r["far"],
                    "n_train": int(trm.sum())})
        log("window", W, variant, round(r["ba"], 4), round(r["macro_f1"], 4))
wdf = pd.DataFrame(win)
NUM["window"] = win
write("window", wdf.pivot(index="W", columns="variant", values=["ba", "macro_f1", "far"]).pipe(
    lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index())

# ============================================================ 4. block length
bl = []
for L in [1, 2, 5, 10, 30, 60]:
    bm = block_mask(F20, L)
    trm = purge(bm, 20)
    m = fit(F20, trm)
    s = score(m, F20[~bm])
    r = metrics(s)
    bl.append({"L": L, "ba": r["ba"], "macro_f1": r["macro_f1"], "far": r["far"], "n_blocks_test": int(len(np.unique(F20[~bm]["time"].dt.floor(f"{L}min"))))})
    log("blocklen", L, round(r["ba"], 4), round(r["macro_f1"], 4))
NUM["blocklen"] = bl
write("blocklen", pd.DataFrame(bl))

# ============================================================ 5. robustness (model trained clean, block split)
mB = models["block"]
test_min = set(mins[~masks["block"]].unique())


def eval_corrupted(R):
    F = feats(R, 20)
    te = F["time"].dt.floor("min").isin(test_min).to_numpy()
    return metrics(score(mB, F[te]))


sig_sd = raw[SIGNALS].std()
rob = {"noise": [], "drift": [], "missing": [], "decimate": []}
for a in [0, 0.01, 0.02, 0.05, 0.1, 0.2]:
    rs = []
    for rep in range(3):
        rng = np.random.default_rng(100 + rep)
        R = raw.copy()
        for c in SIGNALS:
            R[c] = R[c] + rng.normal(0, a * sig_sd[c], len(R))
        rs.append(eval_corrupted(R))
        if a == 0:
            break
    rob["noise"].append({"x": a * 100, "ba": np.mean([r["ba"] for r in rs]), "macro_f1": np.mean([r["macro_f1"] for r in rs]),
                         "far": np.mean([r["far"] for r in rs])})
    log("noise", a, rob["noise"][-1])
for d in [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2]:
    R = raw.copy()
    R[SIGNALS] = R[SIGNALS] * (1 + d / 100)
    r = eval_corrupted(R)
    rob["drift"].append({"x": d, "ba": r["ba"], "macro_f1": r["macro_f1"], "far": r["far"], "recall": r["recall"]})
    log("drift", d, r)
for p in [0, 0.05, 0.1, 0.2, 0.3, 0.5]:
    rs = []
    for rep in range(3):
        rng = np.random.default_rng(200 + rep)
        R = raw[rng.random(len(raw)) >= p].reset_index(drop=True)
        rs.append(eval_corrupted(R))
        if p == 0:
            break
    rob["missing"].append({"x": p * 100, "ba": np.mean([r["ba"] for r in rs]), "macro_f1": np.mean([r["macro_f1"] for r in rs]),
                           "far": np.mean([r["far"] for r in rs])})
    log("missing", p, rob["missing"][-1])
for k in [1, 2, 4, 8]:
    R = raw.iloc[::k].reset_index(drop=True)
    F = feats(R, 20)
    bm = block_mask(F, 1)
    m = fit(F, bm)
    r = metrics(score(m, F[~bm]))
    rob["decimate"].append({"x": k, "hz": 1 / k, "ba": r["ba"], "macro_f1": r["macro_f1"], "far": r["far"], "n": int(len(F))})
    log("decimate", k, r)
NUM["robustness"] = rob
for k, v in rob.items():
    write(f"rob_{k}", pd.DataFrame(v))

# ============================================================ 6. operational
sB = scores["block"]
# raw-signal-only model for contrast
m_raw = fit(F20, masks["block"], multi=False, iso=False, cols=SIGNALS)
s_raw = score(m_raw, F20[~masks["block"]])
m_chr = scores["chrono"]


def thin(x, y, n=120):
    """Keep at most ~n points, evenly spaced along the curve's arc length."""
    x, y = np.asarray(x), np.asarray(y)
    d = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    keep = np.unique(np.searchsorted(d, np.linspace(0, d[-1], n)).clip(0, len(x) - 1))
    return x[keep], y[keep]


for nm, s in [("full", sB), ("raw", s_raw)]:
    fpr, tpr, _ = roc_curve(s["y"], s["p"])
    a, b = thin(fpr, tpr)
    write(f"roc_{nm}", pd.DataFrame({"fpr": a, "tpr": b}))
    # PR for the minority (benign) class: the hard direction
    pr, rc, _ = precision_recall_curve(1 - s["y"], 1 - s["p"])
    a, b = thin(rc, pr)
    write(f"pr_{nm}", pd.DataFrame({"recall": a, "precision": b}))
NUM["roc_auc"] = {"full": roc_auc_score(sB["y"], sB["p"]), "raw": roc_auc_score(s_raw["y"], s_raw["p"])}
NUM["ap_benign"] = {"full": average_precision_score(1 - sB["y"], 1 - sB["p"]),
                    "raw": average_precision_score(1 - s_raw["y"], 1 - s_raw["p"])}

# persistence filter: mean of P(attack) over the last n samples within each contiguous test run
Ft = F20[~masks["block"]].copy()
Ft["p"] = sB["p"]
run = (Ft["rid"].diff() != 1).cumsum()
persist = {}
far_curves = []
for n in [1, 3, 5, 10]:
    sm = Ft.groupby(run)["p"].transform(lambda v: v.rolling(n, min_periods=1).mean()).to_numpy()
    y = sB["y"]
    rows = []
    for thr in np.linspace(0.02, 0.98, 49):
        a = sm >= thr
        rows.append({"thr": thr, "far": a[y == 0].mean(), "recall": a[y == 1].mean()})
    d = pd.DataFrame(rows)
    write(f"far_recall_n{n}", d[["far", "recall"]])
    a = sm >= 0.5
    # event-level: rising edges of the alarm inside benign runs, per benign hour
    ben = Ft["Label"].to_numpy() == "benign"
    edges = 0
    for _, g in pd.DataFrame({"a": a, "ben": ben, "run": run.values}).groupby("run"):
        al = g["a"].to_numpy() & g["ben"].to_numpy()
        edges += int(np.sum(al[1:] & ~al[:-1]) + al[0])
    hours = ben.sum() / 3600
    persist[n] = {"far": float(a[y == 0].mean()), "recall": float(a[y == 1].mean()),
                  "ba": float(0.5 * (a[y == 1].mean() + 1 - a[y == 0].mean())),
                  "false_alarm_events_per_hour": edges / hours, "benign_hours": hours}
    log("persist", n, persist[n])
NUM["persistence"] = persist

# spliced-onset detection delay: real held-out benign context followed by a real held-out attack stretch
rng = np.random.default_rng(SEED)
pos_te = np.flatnonzero(~masks["block"])
rawpos = F20["rid"].to_numpy()
te_raw = np.zeros(len(raw), bool); te_raw[rawpos[pos_te]] = True
runs_raw = []
start = None
for i in range(len(raw) + 1):
    if i < len(raw) and te_raw[i] and (start is None or raw["Attack"].iat[i] == raw["Attack"].iat[start]):
        if start is None:
            start = i
        continue
    if start is not None:
        runs_raw.append((start, i))
    start = i if (i < len(raw) and te_raw[i]) else None
runs_raw = pd.DataFrame(runs_raw, columns=["a", "b"])
runs_raw["attack"] = raw["Attack"].to_numpy()[runs_raw["a"]]
runs_raw["state"] = raw["State"].to_numpy()[runs_raw["a"]]
runs_raw["len"] = runs_raw["b"] - runs_raw["a"]
delay_rows = []
BEN, ATT = 50, 90
for att in ["syn-flood", "tcp-flood", "vuln-scan", "syn-stealth", "Backdoor", "cryptojacking"]:
    A = runs_raw[(runs_raw.attack == att) & (runs_raw.len >= ATT)]
    for st in A["state"].unique():
        Bn = runs_raw[(runs_raw.attack == "none") & (runs_raw.state == st) & (runs_raw.len >= BEN)]
        As = A[A.state == st]
        for _ in range(60):
            ra, rb = As.sample(1, random_state=rng.integers(1e9)).iloc[0], Bn.sample(1, random_state=rng.integers(1e9)).iloc[0]
            seg = pd.concat([raw.iloc[rb.b - BEN: rb.b], raw.iloc[ra.a: ra.a + ATT]]).reset_index(drop=True)
            seg["time"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(len(seg)), "s")
            F = feats(seg, 20)
            p = mB["bin"].predict_proba(X_of(mB, F))[:, 1]
            onset = BEN - 19  # index of first attack sample after the 19 warm-up rows are dropped
            for n in [1, 5]:
                sm = pd.Series(p).rolling(n, min_periods=1).mean().to_numpy() >= 0.5
                hit = np.flatnonzero(sm[onset:])
                delay_rows.append({"attack": att, "state": st, "n": n,
                                   "delay": float(hit[0]) if len(hit) else np.nan,
                                   "pre_alarm": bool(sm[:onset].any())})
dl = pd.DataFrame(delay_rows)
dsum = dl.groupby(["attack", "n"]).agg(med=("delay", "median"), q1=("delay", lambda v: v.quantile(.25)),
                                       q3=("delay", lambda v: v.quantile(.75)),
                                       detected=("delay", lambda v: v.notna().mean()),
                                       pre_alarm=("pre_alarm", "mean")).reset_index()
NUM["delay"] = dsum.to_dict("records")
log("delay\n", dsum)
order = ["syn-flood", "tcp-flood", "vuln-scan", "syn-stealth", "Backdoor", "cryptojacking"]
for n in [1, 5]:
    d = dsum[dsum.n == n].set_index("attack").reindex(order).reset_index()
    d["i"] = np.arange(len(d))
    d["lo"] = d["med"] - d["q1"]
    d["hi"] = d["q3"] - d["med"]
    write(f"delay_n{n}", d[["i", "attack", "med", "lo", "hi", "detected", "pre_alarm"]].fillna(ATT))

# ============================================================ 7. SHAP
booster = mB["bin"].named_estimators_["xgb"].get_booster()
Xte = X_of(mB, F20[~masks["block"]])
samp = Xte.sample(2000, random_state=SEED)
contrib = booster.predict(xgb.DMatrix(samp), pred_contribs=True)
names = list(samp.columns)
imp = np.abs(contrib[:, :-1]).mean(0)
order_f = np.argsort(-imp)[:10]
NUM["shap_global"] = [{"feature": names[i], "imp": float(imp[i]), "signed": float(contrib[:, i].mean())} for i in order_f]
gl = pd.DataFrame({"rank": np.arange(10)[::-1], "feature": [names[i] for i in order_f], "imp": imp[order_f]})
write("shap_global", gl)
grp = F20[~masks["block"]].loc[samp.index, "Attack-Group"].to_numpy()
j = names.index("bus_voltage_V_mean")
k2 = names.index("unsupervised_anomaly_score")
dep = pd.DataFrame({"x": samp.iloc[:, j].to_numpy(), "s": contrib[:, j], "x2": samp.iloc[:, k2].to_numpy(),
                    "s2": contrib[:, k2], "g": grp})
dep = pd.concat([d.sample(min(len(d), 120), random_state=SEED) for _, d in dep.groupby("g")])
for g in GROUPS:
    write(f"shap_dep_{g}", dep[dep.g == g][["x", "s", "x2", "s2"]])
# local explanation: a correctly detected quiet tcp-flood second
Fte = F20[~masks["block"]]
cand = np.flatnonzero((Fte["Attack"] == "tcp-flood").to_numpy() & (sB["p"] > 0.9))
pick = cand[len(cand) // 2]
c1 = booster.predict(xgb.DMatrix(Xte.iloc[[pick]]), pred_contribs=True)[0]
top = np.argsort(-np.abs(c1[:-1]))[:6]
rest = c1[:-1].sum() - c1[top].sum()
loc = pd.DataFrame({"i": np.arange(8)[::-1],
                    "feature": ["base"] + [names[t] for t in top] + ["other"],
                    "val": [c1[-1]] + [float(c1[t]) for t in top] + [rest]})
loc["start"] = np.r_[0, np.cumsum(loc["val"].to_numpy())[:-1]]
loc["end"] = loc["start"] + loc["val"]
write("shap_local", loc)
NUM["shap_local"] = {"attack": "tcp-flood", "time": str(Fte["time"].iloc[pick]), "logit": float(c1.sum()),
                     "p_xgb": float(1 / (1 + np.exp(-c1.sum()))), "p_ens": float(sB["p"][pick]),
                     "values": {names[t]: float(Xte.iloc[pick, t]) for t in top}}

# ============================================================ 8. real traces (idle state, 150 s from each session's middle)
TR = 150
trace_meta = {}
for att in ["none", "syn-flood", "tcp-flood", "vuln-scan", "Backdoor", "cryptojacking"]:
    S = raw[(raw.Attack == att) & (raw.State == "idle")]
    mid = len(S) // 2
    seg = S.iloc[mid - 19: mid + TR].copy()
    for c in ["current_mA", "bus_voltage_V", "power_mW"]:
        seg[c + "_m"] = seg[c].rolling(20).mean()
        seg[c + "_s"] = seg[c].rolling(20).std()
    seg = seg.iloc[19:].reset_index(drop=True)
    seg["t"] = np.arange(len(seg))
    seg["cur_lo"] = seg["current_mA_m"] - seg["current_mA_s"]
    seg["cur_hi"] = seg["current_mA_m"] + seg["current_mA_s"]
    write(f"trace_{att}", seg[["t", "current_mA", "current_mA_m", "cur_lo", "cur_hi", "bus_voltage_V", "bus_voltage_V_m", "power_mW"]], fmt="%.6g")
    trace_meta[att] = {"start": str(seg["time"].iloc[0]), "cur_med": float(seg["current_mA"].median()),
                       "cur_std": float(seg["current_mA"].std())}
NUM["traces"] = trace_meta
# distribution of single readings vs 20-s std over all idle rows: why temporal descriptors matter
idle = F20[F20.State == "idle"]
dist = {}
for att in ["none", "tcp-flood", "vuln-scan", "syn-stealth"]:
    d = idle[idle.Attack == att]
    dist[att] = {"cur_q": d["current_mA"].quantile([.05, .25, .5, .75, .95]).tolist(),
                 "std_q": d["current_mA_std"].quantile([.05, .25, .5, .75, .95]).tolist(),
                 "busm_q": d["bus_voltage_V_mean"].quantile([.05, .25, .5, .75, .95]).tolist()}
NUM["quiet_dist"] = dist
qd = []
for i, att in enumerate(["none", "tcp-flood", "vuln-scan", "syn-stealth"]):
    for key, nm in [("cur_q", "cur"), ("std_q", "std"), ("busm_q", "busm")]:
        q = dist[att][key]
        qd.append({"i": i, "attack": att, "feat": nm, "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4]})
qd = pd.DataFrame(qd)
for nm in ["cur", "std", "busm"]:
    write(f"quiet_{nm}", qd[qd.feat == nm].drop(columns="feat"), fmt="%.6g")

# ============================================================ 9. latency
buf = raw.iloc[1000:1021].copy()
lat_feat, lat_inf = [], []
for _ in range(200):
    t = time.perf_counter()
    f = feats(buf, 20)
    t1 = time.perf_counter()
    mB["bin"].predict_proba(X_of(mB, f))
    t2 = time.perf_counter()
    lat_feat.append(t1 - t); lat_inf.append(t2 - t1)
Xb = X_of(mB, F20.iloc[:20000])
t = time.perf_counter(); mB["bin"].predict_proba(Xb); tb = time.perf_counter() - t
NUM["latency"] = {"feat_ms_median": 1000 * float(np.median(lat_feat)), "infer_ms_median": 1000 * float(np.median(lat_inf)),
                  "infer_ms_p95": 1000 * float(np.percentile(lat_inf, 95)),
                  "batch_rows_per_s": 20000 / tb,
                  "model_mb": len(pickle.dumps(mB["bin"])) / 1e6, "iso_mb": len(pickle.dumps(mB["iso"])) / 1e6,
                  "multi_mb": len(pickle.dumps(mB["multi"])) / 1e6}
log("latency", NUM["latency"])

# ------------------------------------------------------------------ confusions + strips
from sklearn.metrics import confusion_matrix  # noqa: E402
yb = (sB["p"] >= .5).astype(int)
NUM["cm_bin"] = confusion_matrix(sB["y"], yb, labels=[1, 0]).tolist()
NUM["cm_grp"] = confusion_matrix(sB["g"], sB["gp"], labels=GROUPS).tolist()
write("strips", strip)

(ROOT / "scripts" / "paper_numbers_v2.json").write_text(json.dumps(NUM, indent=1, default=float))
log("done")
