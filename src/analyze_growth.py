"""
Analysis of the growth experiment: model-selection strategies, Wilcoxon tests,
threshold sensitivity and the two figures of the paper.

Usage: python src/analyze_growth.py   (after growth_experiment.py)
"""
import os, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "work", "growth_preds")
OUT = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
C = 25
M = {"M1": "M1 BKT literature", "M2": "M2 BKT fitted", "M3": "M3 Logistic regression", "M4": "M4 XGBoost", "M0": "M0 Skill mean"}

def ece(y, p, bins=10):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))

def strategies(d, switch_xgb=100, switch_lr=25):
    """Return dict strategy -> Series of chosen model column per stage."""
    K = d.cohort.max() + 1
    st = {}
    aucs = {k: {m: roc_auc_score(g.correct, g[M[m]]) for m in ["M1", "M2", "M3", "M4"] if g[M[m]].notna().all()}
            for k, g in d.groupby("cohort")}
    st["Fixed: BKT literature"] = {k: "M1" for k in range(K)}
    for m, lab in [("M2", "Fixed: BKT fitted"), ("M3", "Fixed: logistic regression"), ("M4", "Fixed: XGBoost")]:
        st[lab] = {k: ("M1" if k == 0 else m) for k in range(K)}
    def rule(k):
        n = C * k
        return "M1" if n < switch_lr else ("M3" if n < switch_xgb else "M4")
    st["Threshold rule"] = {k: rule(k) for k in range(K)}
    val = {0: "M1"}
    for k in range(1, K):
        prev = aucs[k - 1]
        val[k] = max(prev, key=prev.get)
    st["Validation-based switching"] = val
    st["Oracle (hindsight)"] = {k: max(aucs[k], key=aucs[k].get) for k in range(K)}
    return st, aucs

def apply(d, choice):
    return np.concatenate([g[M[choice[k]]].values for k, g in d.groupby("cohort")]), \
           np.concatenate([g.correct.values for k, g in d.groupby("cohort")]), \
           np.concatenate([np.full(len(g), k) for k, g in d.groupby("cohort")])

rows, stage_rows, choice_rows, sens = [], [], [], []
for f in sorted(glob.glob(f"{P}/*.parquet")):
    order = os.path.basename(f)[:-8]
    d = pd.read_parquet(f)
    st, aucs = strategies(d)
    for k, a in aucs.items():
        for m, v in a.items():
            stage_rows.append({"order": order, "stage": k, "n_train": C * k, "model": m, "auc": v})
    for name, ch in st.items():
        p, y, kk = apply(d, ch)
        for phase, mask in [("all", kk >= 1), ("early (25-100)", (kk >= 1) & (kk <= 4)), ("late (125-500)", kk >= 5)]:
            stage_auc = [roc_auc_score(y[kk == k], p[kk == k]) for k in np.unique(kk[mask])]
            rows.append({"order": order, "strategy": name, "phase": phase,
                         "pooled_auc": roc_auc_score(y[mask], p[mask]), "mean_stage_auc": float(np.mean(stage_auc)),
                         "ece": ece(y[mask], p[mask]), "rmse": float(np.sqrt(np.mean((y[mask] - p[mask]) ** 2)))})
        for k, m in ch.items():
            choice_rows.append({"order": order, "strategy": name, "stage": k, "model": m})
    for sw in [50, 75, 100, 150, 200, 300]:
        ch = strategies(d, switch_xgb=sw)[0]["Threshold rule"]
        p, y, kk = apply(d, ch)
        m = kk >= 1
        sens.append({"order": order, "switch_to_xgb_at": sw, "pooled_auc": roc_auc_score(y[m], p[m]),
                     "mean_stage_auc": float(np.mean([roc_auc_score(y[kk == k], p[kk == k]) for k in range(1, kk.max() + 1)]))})

R = pd.DataFrame(rows); S = pd.DataFrame(stage_rows); CH = pd.DataFrame(choice_rows); SE = pd.DataFrame(sens)
R.to_csv(f"{OUT}/strategy_by_order.csv", index=False); S.to_csv(f"{OUT}/stage_auc.csv", index=False)
CH.to_csv(f"{OUT}/choices.csv", index=False); SE.to_csv(f"{OUT}/threshold_sensitivity.csv", index=False)

rnd = R[R.order != "chrono"]
summ = rnd.groupby(["phase", "strategy"]).agg(pooled_auc=("pooled_auc", "mean"), sd=("pooled_auc", "std"),
        mean_stage_auc=("mean_stage_auc", "mean"), ece=("ece", "mean"), rmse=("rmse", "mean")).round(4)
chrono = R[R.order == "chrono"].set_index(["phase", "strategy"])[["pooled_auc", "mean_stage_auc", "ece"]].round(4)
summ = summ.join(chrono, rsuffix="_chrono")
summ.to_csv(f"{OUT}/summary.csv"); print(summ.to_string())

tests = {}
for phase in ["all", "early (25-100)", "late (125-500)"]:
    a = rnd[(rnd.phase == phase)].pivot(index="order", columns="strategy", values="pooled_auc")
    for other in a.columns:
        if other == "Threshold rule": continue
        diff = a["Threshold rule"] - a[other]
        try: p = float(wilcoxon(diff).pvalue)
        except ValueError: p = float("nan")
        tests[f"{phase} | rule - {other}"] = {"mean_diff": round(float(diff.mean()), 4), "min": round(float(diff.min()), 4),
                                              "max": round(float(diff.max()), 4), "wins": int((diff > 0).sum()), "p": p}
json.dump(tests, open(f"{OUT}/tests.json", "w"), indent=1)
for k, v in tests.items(): print(k, v)

curve = S[S.order != "chrono"].groupby(["n_train", "model"]).auc.agg(["mean", "std"]).reset_index()
curve.to_csv(f"{OUT}/stage_curve.csv", index=False)
best = curve.loc[curve.groupby("n_train")["mean"].idxmax()]; print(best.to_string())
print(SE[SE.order != "chrono"].groupby("switch_to_xgb_at")[["pooled_auc", "mean_stage_auc"]].mean().round(4))
print(SE[SE.order == "chrono"].set_index("switch_to_xgb_at")[["pooled_auc"]].round(4))
vs = CH[(CH.strategy == "Validation-based switching") & (CH.order != "chrono")]
print(vs.groupby(["stage", "model"]).size().unstack(fill_value=0))

# Figure 1: per-stage AUC of candidate models (random orders)
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
sty = {"M1": ("BKT, literature", "#7f7f7f", "--", None), "M2": ("BKT, fitted", "#2ca02c", "-", "s"),
       "M3": ("Logistic regression", "#1f77b4", "-", "o"), "M4": ("XGBoost", "#d62728", "-", "^")}
for m, (lab, col, ls, mk) in sty.items():
    c = curve[curve.model == m]
    ax.errorbar(c.n_train, c["mean"], yerr=c["std"] / np.sqrt(10), label=lab, color=col, ls=ls, marker=mk, ms=3, lw=1, capsize=1.5)
for x in (25, 100): ax.axvline(x, color="k", lw=0.5, ls=":")
ax.set_xlim(-15, 520)
ax.set_xlabel("Learners already on the platform"); ax.set_ylabel("AUC on next cohort")
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.grid(alpha=0.2); fig.tight_layout()
fig.savefig(f"{FIG}/fig_stage_auc.png"); plt.close(fig)

# Figure 2: threshold sensitivity
fig, ax = plt.subplots(figsize=(3.4, 2.0), dpi=300)
g = SE[SE.order != "chrono"].groupby("switch_to_xgb_at").pooled_auc.agg(["mean", "std"])
ax.errorbar(g.index, g["mean"], yerr=g["std"] / np.sqrt(10), marker="o", ms=3, color="#1f77b4", lw=1, capsize=2, label="random orders")
gc = SE[SE.order == "chrono"].set_index("switch_to_xgb_at").pooled_auc
ax.plot(gc.index, gc.values, marker="s", ms=3, color="#ff7f0e", lw=1, label="chronological order")
ax.set_xlabel("Switch to XGBoost after N learners"); ax.set_ylabel("Pooled AUC"); ax.legend(frameon=False, fontsize=7)
ax.grid(alpha=0.2); fig.tight_layout(); fig.savefig(f"{FIG}/fig_threshold.png"); plt.close(fig)
