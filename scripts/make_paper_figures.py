"""
Generate every figure (vector PDF) and the numbers used in overleaf/main.tex.

Run from the repository root (needs data/raw/EVSE-B-PowerCombined.csv and
benchmarks/evdetect/results/benchmark_results.json):
    python scripts/make_paper_figures.py
Writes overleaf/figures/*.pdf and scripts/paper_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.pipeline import Engine  # noqa: E402

OUT = ROOT / "overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C_BASE, C_RAW, C_OURS = "#9aa5b1", "#d8b365", "#3b5ba5"   # colour-blind safe trio
C_TRAIN, C_TEST = "#3b5ba5", "#e07b39"
COL, FULL = 3.45, 7.05   # IEEE column / text width in inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ train
e = Engine()
e.train("block")
m = e.trained.metrics
numbers = {"block": m}

# ------------------------------------------------- Fig 1: split protocols
fig, axes = plt.subplots(3, 1, figsize=(FULL, 1.75), sharex=True)
rng = np.random.default_rng(3)
n = 60
titles = ["(a) Random row split: test rows sit between training rows; their 20-s windows overlap $\\Rightarrow$ leakage",
          "(b) 1-minute block split (adopted): whole minutes go to train or test; overlap only at block edges",
          "(c) Chronological 80/20 split: no overlap, but the final 20% contains only host attacks (distribution shift)"]
assign = [rng.random(n) < 0.2,
          np.repeat(rng.random(n // 6) < 0.25, 6),
          np.arange(n) >= int(0.8 * n)]
assign[1][24:30] = True
for ax, t, a in zip(axes, titles, assign):
    for i in range(n):
        ax.add_patch(Rectangle((i, 0), 0.92, 1, color=C_TEST if a[i] else C_TRAIN, lw=0))
    ax.set_xlim(0, n); ax.set_ylim(0, 2.1); ax.axis("off")
    ax.text(0, 1.55, t, fontsize=7.2, ha="left")
axes[-1].text(n, -0.75, "time (1 cell = 1 sample)", ha="right", fontsize=6.5)
h = [Rectangle((0, 0), 1, 1, color=C_TRAIN), Rectangle((0, 0), 1, 1, color=C_TEST)]
fig.legend(h, ["train", "test"], loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.08))
fig.subplots_adjust(hspace=0.15)
save(fig, "fig_splits")

# ------------------------------------------------- Fig 2: confusion matrices
fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 1.62), gridspec_kw={"width_ratios": [1, 1.6]})


def cm_plot(ax, cm, labels, title):
    cm = np.asarray(cm, float)
    rn = cm / cm.sum(1, keepdims=True)
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{rn[i, j]*100:.0f}%", ha="center", va="center", fontsize=6.3,
                    color="white" if rn[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


cm_plot(a1, m["binary"]["confusion"], ["attack", "benign"], "(a) Binary")
a1.set_ylabel("true")
cm_plot(a2, m["multiclass"]["confusion"], ["DoS", "host", "none", "recon"], "(b) Attack group")
fig.tight_layout(w_pad=0.6)
save(fig, "fig_confusion")

# ------------------------------------------------- Fig 3: SHAP importance
gs = m["global_shap"][:10][::-1]
fig, ax = plt.subplots(figsize=(COL, 1.85))
names = [g["feature"].replace("unsupervised_anomaly_score", "IF anomaly score").replace("_", "\\_") for g in gs]
ax.barh(range(len(gs)), [g["importance"] for g in gs], color=C_OURS, height=0.68)
ax.set_yticks(range(len(gs)), [f"$\\mathtt{{{n}}}$" if n != "IF anomaly score" else n for n in names], fontsize=6.6)
ax.set_xlabel("mean $|$SHAP$|$ (log-odds)")
for i, g in enumerate(gs):
    ax.text(g["importance"] + 0.02, i, f"{g['importance']:.2f}", va="center", fontsize=6.2)
ax.set_xlim(0, max(g["importance"] for g in gs) * 1.15)
save(fig, "fig_shap")

# ------------------------------------------------- Fig 4: benchmark
bench = json.loads((ROOT / "benchmarks/evdetect/results/benchmark_results.json").read_text())
numbers["benchmark"] = bench["runs"]
scen = [("binary", "full", "Binary\nfull"), ("binary", "charging", "Binary\ncharging"),
        ("multiclass", "full", "5-class\nfull"), ("multiclass", "charging", "5-class\ncharging")]
fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.75), sharey=True)
for ax, (proto, title) in zip(axes, [("evdetect", "(a) Protocol A: EVDetect's stratified random row split"),
                                     ("block", "(b) Protocol B: leakage-aware 1-minute blocks, block bootstrap")]):
    for i, (task, scope, lab) in enumerate(scen):
        rows = {r["model"]: r["metrics"]["f1"] for r in bench["runs"]
                if r["protocol"] == proto and r["task"] == task and r["scope"] == scope}
        best = max(("EVDetect RF", "EVDetect XGBoost"), key=lambda k: rows[k]["point"])
        for k, (mod, col, lbl) in enumerate([(best, C_BASE, "EVDetect (best of RF/XGB)"),
                                             ("Ours (raw features)", C_RAW, "Ours, raw signals (ablation)"),
                                             ("Ours (full pipeline)", C_OURS, "Ours, full pipeline")]):
            f = rows[mod]; x = i + (k - 1) * 0.26
            ax.bar(x, f["point"], 0.26, color=col, label=lbl if i == 0 else None,
                   yerr=[[f["point"] - f["lo"]], [f["hi"] - f["point"]]],
                   error_kw={"elinewidth": 0.6, "capsize": 1.4})
            if k == 2:
                ax.text(x, f["hi"] + 0.012, f"{f['point']:.3f}", ha="center", fontsize=6)
    ax.set_xticks(range(4), [s[2] for s in scen]); ax.set_ylim(0.55, 1.03)
    ax.set_title(title, loc="left")
axes[0].set_ylabel("macro-F1 (95% CI)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "fig_benchmark")

# ------------------------------------------------- Fig 0: pipeline
fig, ax = plt.subplots(figsize=(COL, 1.25))
ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
steps = [("4 power channels\n$\\approx$1 Hz wattmeter", 2, 22), ("20-sample transient\ndescriptors (24)", 35, 22),
         ("Isolation Forest\nscore (train-only)", 68, 22),
         ("Soft vote (XGB,\nLGBM, RF): attack?", 68, 2), ("Multiclass XGB\n(which group?)", 35, 2), ("Alarm + TreeSHAP\nexplanation", 2, 2)]
for txt, x, y in steps:
    ax.add_patch(FancyBboxPatch((x, y), 29, 15, boxstyle="round,pad=0.4,rounding_size=2", fc="white", ec=C_OURS, lw=0.8))
    ax.text(x + 14.5, y + 7.5, txt, ha="center", va="center", fontsize=6.6)
arr = dict(arrowstyle="->", lw=0.7, color="black")
ax.annotate("", (34.6, 29.5), (31.4, 29.5), arrowprops=arr)
ax.annotate("", (67.6, 29.5), (64.4, 29.5), arrowprops=arr)
ax.annotate("", (82.5, 17.6), (82.5, 21.4), arrowprops=arr)
ax.annotate("", (64.4, 9.5), (67.6, 9.5), arrowprops=arr)
ax.annotate("", (31.4, 9.5), (34.6, 9.5), arrowprops=arr)
save(fig, "fig_pipeline")

(ROOT / "scripts" / "paper_numbers.json").write_text(json.dumps(numbers, indent=1, default=str))
print("figures written to", OUT)
