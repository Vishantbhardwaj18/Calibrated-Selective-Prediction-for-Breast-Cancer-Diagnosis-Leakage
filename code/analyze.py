import pickle, json, sys, numpy as np
from scipy import stats
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.pkl", "rb"))
res, names, yall = D["res"], D["names"], D["y"]
NF = len(res); NR = max(r["repeat"] for r in res) + 1
S_LIST = [0.95, 0.97, 0.98, 0.99, 1.00]
R_LIST = [1, 2, 3, 5, 10, 20]
OUT = {}
eps = 1e-6


def cm(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fn, fp, tn


def ece(y, p, bins=8):
    o = np.argsort(p); e = 0
    for b in np.array_split(o, bins):
        e += len(b) / len(y) * abs(y[b].mean() - p[b].mean())
    return e


def label_metrics(y, pred):
    tp, fn, fp, tn = cm(y, pred)
    return dict(acc=(tp + tn) / len(y), sens=tp / (tp + fn), spec=tn / (tn + fp), fn=fn, fp=fp)


def prob_metrics(y, p):
    p = np.clip(p, eps, 1 - eps)
    return dict(auc=roc_auc_score(y, p), ll=log_loss(y, p), brier=brier_score_loss(y, p))


def fold_series(getp, t=0.5):
    rows = []
    for r in res:
        p = getp(r)
        m = label_metrics(r["y_te"], (p >= (t(r) if callable(t) else t)).astype(int))
        m.update(prob_metrics(r["y_te"], p)); rows.append(m)
    return rows


def pooled(getp, rep):
    idx = np.concatenate([r["te"] for r in res if r["repeat"] == rep])
    p = np.concatenate([getp(r) for r in res if r["repeat"] == rep])
    return yall[idx], p


def ece_rep(getp):
    return [ece(*pooled(getp, k)) for k in range(NR)]


def ms(rows, key):
    v = np.array([r[key] for r in rows]); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


def nb_test(a, b, ntest_over_ntrain=0.25):
    """Nadeau-Bengio corrected resampled t-test and Wilcoxon on paired per-fold differences."""
    d = np.array(a) - np.array(b); n = len(d)
    if np.allclose(d, 0): return 1.0, 1.0, 0.0
    t = d.mean() / np.sqrt((1 / n + ntest_over_ntrain) * d.var(ddof=1))
    p_nb = 2 * stats.t.sf(abs(t), n - 1)
    try: p_w = stats.wilcoxon(d, zero_method="zsplit").pvalue
    except Exception: p_w = 1.0
    return p_nb, p_w, d.mean()


# ---------------------------------------------------------------- series
G = {
    "stack_cal": lambda r: r["full"]["p_cal"],
    "stack_raw": lambda r: r["full"]["p_raw"],
    "svm_platt": lambda r: r["svm_platt"],
}
ser = {k: fold_series(f) for k, f in G.items()}
ser["stack_cal_s98"] = fold_series(G["stack_cal"], lambda r: r["full_thr"][0.98])
ser["svm_own"] = [dict(label_metrics(r["y_te"], r["svm_own_pred"])) for r in res]
ser["svm_train"] = [dict(label_metrics(r["y_te"], r["svm_train_pred"])) for r in res]
for v in ["noprune", "anova_only", "all30"]:
    ser[v] = fold_series(lambda r, v=v: r[v]["p_cal"])
ser["avg"] = fold_series(lambda r: r["full"]["p_avg"])
for b in ["svm", "logreg", "rf", "gb", "knn", "mlp"]:
    ser["b_" + b] = fold_series(lambda r, b=b: r["full"]["base_" + b])

ks = np.array([r["k"] for r in res])
OUT["k_mean"] = float(ks.mean()); OUT["k_counts"] = {int(k): int((ks == k).sum()) for k in np.unique(ks)}
OUT["n_folds"] = NF; OUT["n_repeats"] = NR


def row_label(key):
    s = ser[key]
    return {m: ms(s, m) for m in ["acc", "sens", "spec", "fn", "fp"]}


OUT["main"] = {k: row_label(k) for k in ["svm_own", "svm_train", "stack_cal", "stack_cal_s98", "svm_platt", "stack_raw"]}


def pooled_err(pred_fn):
    out = []
    for k in range(NR):
        fn = fp = 0
        for r in res:
            if r["repeat"] != k: continue
            _, a, b, _ = cm(r["y_te"], pred_fn(r)); fn += a; fp += b
        out.append((fn, fp))
    return np.array(out)


PRED = {
    "svm_own": lambda r: r["svm_own_pred"],
    "svm_train": lambda r: r["svm_train_pred"],
    "svm_platt@.5": lambda r: (r["svm_platt"] >= .5).astype(int),
    "stack_raw@.5": lambda r: (r["full"]["p_raw"] >= .5).astype(int),
    "stack_cal@.5": lambda r: (r["full"]["p_cal"] >= .5).astype(int),
}
for s in S_LIST:
    PRED[f"stack_s{s:.2f}"] = (lambda s: lambda r: (r["full"]["p_cal"] >= r["full_thr"][s]).astype(int))(s)
OUT["pooled_err"] = {k: pooled_err(f).mean(0).tolist() for k, f in PRED.items()}   # [missed, false alarms] per 569

prob_keys = {"Stack, calibrated": "stack_cal", "Stack, uncalibrated": "stack_raw", "SVM + Platt": "svm_platt",
             "Average of six base learners": "avg", "SVM (base)": "b_svm", "Logistic regression": "b_logreg",
             "Random forest": "b_rf", "Gradient boosting": "b_gb", "k-NN": "b_knn", "MLP": "b_mlp",
             "Ablation: no pruning": "noprune", "Ablation: ANOVA-F ranking only": "anova_only",
             "Ablation: all 30 features": "all30"}
gp = {"stack_cal": G["stack_cal"], "stack_raw": G["stack_raw"], "svm_platt": G["svm_platt"],
      "avg": lambda r: r["full"]["p_avg"], "noprune": lambda r: r["noprune"]["p_cal"],
      "anova_only": lambda r: r["anova_only"]["p_cal"], "all30": lambda r: r["all30"]["p_cal"]}
for b in ["svm", "logreg", "rf", "gb", "knn", "mlp"]:
    gp["b_" + b] = (lambda b: lambda r: r["full"]["base_" + b])(b)
OUT["prob"] = {}
for lab, k in prob_keys.items():
    s = ser[k]; e = ece_rep(gp[k])
    OUT["prob"][lab] = {m: ms(s, m) for m in ["acc", "sens", "auc", "ll", "brier", "fn", "fp"]}
    OUT["prob"][lab]["ece"] = (float(np.mean(e)), float(np.std(e, ddof=1)) if len(e) > 1 else 0.0)

OUT["k_feats"] = {v: float(np.mean([len(r[v + "_idx"]) for r in res])) for v in ["full", "noprune", "anova_only", "all30"]}

C = np.abs(spearmanr(load_breast_cancer().data).correlation)


def red(idx):
    idx = list(idx); sub = C[np.ix_(idx, idx)].copy(); np.fill_diagonal(sub, 0)
    return float(sub.max()), int((np.triu(sub, 1) > 0.9).sum())


OUT["redundancy"] = {v: np.mean([red(r[v + "_idx"]) for r in res], axis=0).tolist() for v in ["full", "noprune", "anova_only"]}


def cost_rows():
    out = {}

    def cost(pred_fn, q):
        v = []
        for k in range(NR):
            tot = 0
            for r in res:
                if r["repeat"] != k: continue
                _, fn, fp, _ = cm(r["y_te"], pred_fn(r, q)); tot += q * fn + fp
            v.append(tot / 569 * 100)
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    M = {
        "SVM grid, test-set scaling [2], t=0.5": lambda r, q: r["svm_own_pred"],
        "SVM grid, train-set scaling, t=0.5": lambda r, q: r["svm_train_pred"],
        "Stack + CFR-P (uncalibrated), t=1/(1+r)": lambda r, q: (r["full"]["p_raw"] >= 1 / (1 + q)).astype(int),
        "Stack + CFR-P + calibration, t=0.5": lambda r, q: (r["full"]["p_cal"] >= .5).astype(int),
        "Stack + CFR-P + calibration, t=1/(1+r)": lambda r, q: (r["full"]["p_cal"] >= 1 / (1 + q)).astype(int),
        "SVM + Platt, t=1/(1+r)": lambda r, q: (r["svm_platt"] >= 1 / (1 + q)).astype(int),
        "Stack + calibration, sens>=0.98": lambda r, q: (r["full"]["p_cal"] >= r["full_thr"][0.98]).astype(int),
    }
    for k, f in M.items():
        out[k] = {q: cost(f, q) for q in R_LIST}
    return out


COST = cost_rows()
OUT["cost"] = {k: {str(q): v for q, v in d.items()} for k, d in COST.items()}


def cmp(a, b, key):
    return nb_test([x[key] for x in ser[a]], [x[key] for x in ser[b]])


T = {
    "acc: stack_cal vs svm_own": cmp("stack_cal", "svm_own", "acc"),
    "acc: stack_cal vs svm_train": cmp("stack_cal", "svm_train", "acc"),
    "acc: stack_cal vs svm_platt": cmp("stack_cal", "svm_platt", "acc"),
    "ll: stack_cal vs svm_platt": cmp("stack_cal", "svm_platt", "ll"),
    "ll: stack_cal vs stack_raw": cmp("stack_cal", "stack_raw", "ll"),
    "brier: stack_cal vs svm_platt": cmp("stack_cal", "svm_platt", "brier"),
    "auc: stack_cal vs svm_platt": cmp("stack_cal", "svm_platt", "auc"),
    "ll: full vs noprune": cmp("stack_cal", "noprune", "ll"),
    "ll: full vs anova_only": cmp("stack_cal", "anova_only", "ll"),
    "ll: full vs all30": cmp("stack_cal", "all30", "ll"),
    "ll: full vs avg": cmp("stack_cal", "avg", "ll"),
    "ll: full vs base svm": cmp("stack_cal", "b_svm", "ll"),
    "ll: full vs base logreg": cmp("stack_cal", "b_logreg", "ll"),
    "fn: s98 vs svm_own": cmp("stack_cal_s98", "svm_own", "fn"),
    "fn: s98 vs svm_train": cmp("stack_cal_s98", "svm_train", "fn"),
    "fn: s98 vs stack@.5": cmp("stack_cal_s98", "stack_cal", "fn"),
}
OUT["tests"] = {k: dict(p_nb=float(v[0]), p_wilcoxon=float(v[1]), mean_diff=float(v[2])) for k, v in T.items()}
json.dump(OUT, open("analysis.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})
CB = {"green": "#009E73", "blue": "#0072B2", "orange": "#E69F00", "pink": "#CC79A7", "grey": "#808080", "sky": "#56B4E9"}

# operating points
ths = np.unique(np.concatenate([np.logspace(-6, -1, 200), np.linspace(.1, .9, 300), 1 - np.logspace(-6, -1, 100)]))
FNc = np.zeros(len(ths)); FPc = np.zeros(len(ths))
for k in range(NR):
    y, p = pooled(G["stack_cal"], k)
    for i, t in enumerate(ths):
        pr = p >= t; FNc[i] += ((~pr) & (y == 1)).sum() / NR; FPc[i] += (pr & (y == 0)).sum() / NR
fig, ax = plt.subplots(figsize=(5.4, 4.3))
ax.plot(FPc, FNc, color=CB["green"], lw=1.8, label="Proposed, all thresholds")
ax.scatter(*OUT["pooled_err"]["svm_own"][::-1], marker="X", s=60, color=CB["grey"], zorder=5, label="SVM, test-set scaling [2]")
ax.scatter(*OUT["pooled_err"]["svm_train"][::-1], marker="D", s=45, color=CB["blue"], zorder=5, label="SVM, train-set scaling")
pts = {"default t=0.5": OUT["pooled_err"]["stack_cal@.5"]}
for s in S_LIST: pts[f"sens ≥ {s:.2f}"] = OUT["pooled_err"][f"stack_s{s:.2f}"]
offs = {"default t=0.5": (28, 34), "sens ≥ 0.95": (62, 12), "sens ≥ 0.97": (30, -24),
        "sens ≥ 0.98": (-20, 34), "sens ≥ 0.99": (14, 22), "sens ≥ 1.00": (-70, 22)}
for lab, (fn, fp) in pts.items():
    ax.scatter(fp, fn, s=22, color="#222", zorder=6)
    if fp < 110:
        ax.annotate(lab, (fp, fn), xytext=offs[lab], textcoords="offset points", fontsize=7,
                    arrowprops=dict(arrowstyle="-", color="#777", lw=.7))
ax.set_xlim(-3, 110); ax.set_ylim(-.7, 20)
ax.set_xlabel("False alarms per 569 patients (benign flagged malignant)")
ax.set_ylabel("Missed malignant per 569 patients"); ax.set_title("Operating points, averaged over repeats", fontsize=9)
ax.legend(frameon=False, fontsize=7.5); fig.tight_layout(); fig.savefig("fig_operating.png", dpi=220); plt.close(fig)

# cost
fig, ax = plt.subplots(figsize=(5.8, 4.6))
sty = {"SVM grid, test-set scaling [2], t=0.5": (CB["grey"], "X", "-"),
       "SVM grid, train-set scaling, t=0.5": (CB["blue"], "D", "-"),
       "Stack + CFR-P (uncalibrated), t=1/(1+r)": (CB["orange"], "o", "--"),
       "Stack + CFR-P + calibration, t=0.5": (CB["green"], "s", ":"),
       "Stack + CFR-P + calibration, t=1/(1+r)": (CB["green"], "s", "-"),
       "SVM + Platt, t=1/(1+r)": (CB["pink"], "^", "-")}
for lab, (c, m, ls) in sty.items():
    ax.plot(R_LIST, [COST[lab][q][0] for q in R_LIST], color=c, marker=m, ls=ls, ms=5, lw=1.6, label=lab)
ax.set_xscale("log"); ax.set_xticks(R_LIST); ax.set_xticklabels(R_LIST); ax.minorticks_off()
ax.set_xlabel("Cost ratio r (one missed malignant = r false alarms)")
ax.set_ylabel("Expected cost per 100 patients (units of one false alarm)")
ax.set_title("Decision cost by cost ratio", fontsize=9); ax.legend(frameon=False, fontsize=6.8, loc="upper left")
fig.tight_layout(); fig.savefig("fig_cost.png", dpi=220); plt.close(fig)

# reliability
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.plot([0, 1], [0, 1], "--", color=CB["grey"], lw=1, label="perfect")
rel = {"Stack, uncalibrated": (G["stack_raw"], CB["orange"], "o"), "Stack, Platt-calibrated": (G["stack_cal"], CB["green"], "s"),
       "SVM + Platt": (G["svm_platt"], CB["pink"], "^"), "Random forest": (gp["b_rf"], CB["sky"], "v")}
for lab, (f, c, m) in rel.items():
    xs = np.zeros(8); ys = np.zeros(8)
    for k in range(NR):
        y, p = pooled(f, k); o = np.argsort(p)
        for i, b in enumerate(np.array_split(o, 8)):
            xs[i] += p[b].mean() / NR; ys[i] += y[b].mean() / NR
    ax.plot(xs, ys, marker=m, color=c, lw=1.5, ms=5, label=lab)
ax.set_xlabel("Predicted probability of malignancy"); ax.set_ylabel("Observed fraction malignant")
ax.set_title("Reliability (8 equal-count bins, pooled outer folds)", fontsize=9); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig("fig_reliability.png", dpi=220); plt.close(fig)

# feature stability and importance
cnt = np.zeros(30)
for r in res:
    for j in r["full_idx"]: cnt[j] += 1
imp = {j: [] for j in range(30)}
for r in res:
    if "perm_imp" in r:
        for j, v in r["perm_imp"].items(): imp[j].append(v)
order = [j for j in np.argsort(-cnt, kind="stable") if cnt[j] > 0][:15]
json.dump({"selection_pct": {names[j]: float(100 * cnt[j] / NF) for j in order},
           "perm_imp": {names[j]: (float(np.mean(imp[j])) if imp[j] else None) for j in order}},
          open("features.json", "w"), indent=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 4.4), sharey=True)
yy = np.arange(len(order))[::-1]
a1.barh(yy, [100 * cnt[j] / NF for j in order], color=CB["blue"]); a1.set_yticks(yy); a1.set_yticklabels([names[j] for j in order])
a1.set_xlabel("Selected in % of outer folds"); a1.set_title("Selection frequency of CFR-P", fontsize=9)
a2.barh(yy, [np.mean(imp[j]) if imp[j] else 0 for j in order], color=CB["orange"])
a2.set_xlabel("Permutation importance (increase in log-loss)"); a2.set_title("Importance in the fitted model (held-out folds)", fontsize=9)
fig.tight_layout(); fig.savefig("fig_features.png", dpi=220); plt.close(fig)
print("done")
