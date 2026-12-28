"""Class-conditional (Mondrian) conformal deferral on top of the calibrated stack and the tuned SVM.
Calibration set = cross-fitted calibrated training probabilities of each outer fold (test data never used)."""
import pickle, json, sys, numpy as np
from scipy import stats

D = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.pkl", "rb"))
res = D["res"]; NR = max(r["repeat"] for r in res) + 1
ALPHAS = [0.01, 0.02, 0.05, 0.10]


def qhat(pcf, y, alpha):
    q = {}
    for c in (0, 1):
        pc = pcf if c == 1 else 1 - pcf
        sc = np.sort(1 - pc[y == c]); n = len(sc)
        rank = int(np.ceil((n + 1) * (1 - alpha)))
        q[c] = sc[rank - 1] if rank <= n else np.inf
    return q


def conformal(p, pcf, ytr, alpha):
    q = qhat(pcf, ytr, alpha)
    in1 = (1 - p) <= q[1]          # malignant in prediction set
    in0 = p <= q[0]                # benign in prediction set (score 1 - p(0) = p)
    single = in1 ^ in0
    return in0, in1, single, in1.astype(int)


def band(p, pcf, ytr, alpha):
    """Naive baseline: defer when |p - 0.5| < w. w is the smallest width whose band on the training
    (cross-fitted) probabilities defers at least the training conformal deferral rate at this alpha."""
    _, _, s_tr, _ = conformal(pcf, pcf, ytr, alpha)
    rate = 1 - s_tr.mean()
    d = np.sort(np.abs(pcf - 0.5)); m = int(np.ceil(rate * len(d) - 1e-12))
    w = 0.0 if m == 0 else float(np.nextafter(d[m - 1], np.inf))
    auto = np.abs(p - 0.5) >= w
    return auto, (p >= 0.5).astype(int)


def counts(y, auto, pred):
    return dict(missed=int((auto & (pred == 0) & (y == 1)).sum()), fa=int((auto & (pred == 1) & (y == 0)).sum()),
                defer=int((~auto).sum()), defer_m=int((~auto & (y == 1)).sum()), defer_b=int((~auto & (y == 0)).sum()),
                acc_n=int((auto & (pred == y)).sum()), auto_n=int(auto.sum()))


def fold_stats(model, alpha, r):
    p = r["full"]["p_cal"] if model == "stack" else r["svm_platt"]
    pcf = r["full_pcf"] if model == "stack" else r["svm_pcf"]
    y = r["y_te"]
    in0, in1, single, pred = conformal(p, pcf, r["ytr"], alpha)
    c = counts(y, single, pred)
    c["cov_m"] = float(in1[y == 1].mean()); c["cov_b"] = float(in0[y == 0].mean())
    return c


def default_stats(r):
    y = r["y_te"]; p = r["full"]["p_cal"]
    return counts(y, np.ones(len(y), bool), (p >= .5).astype(int))


def band_stats(alpha, r):
    auto, pred = band(r["full"]["p_cal"], r["full_pcf"], r["ytr"], alpha)
    return counts(r["y_te"], auto, pred)


def agg(rows):
    """per-569 counts (sum within repeat, mean over repeats) and fold means of coverage."""
    out = {}
    for k in ["missed", "fa", "defer", "defer_m", "defer_b"]:
        out[k] = float(np.mean([sum(x[k] for x, r in zip(rows, res) if r["repeat"] == rep) for rep in range(NR)]))
    for k in ["cov_m", "cov_b"]:
        if k in rows[0]: out[k] = float(100 * np.mean([x[k] for x in rows]))
    out["defer_pct"] = 100 * out["defer"] / 569
    n_auto = np.sum([x["auto_n"] for x in rows]); out["auto_acc"] = float(100 * np.sum([x["acc_n"] for x in rows]) / n_auto)
    return out


def nb(a, b):
    d = np.array(a, float) - np.array(b, float); n = len(d)
    if np.allclose(d, 0): return dict(diff=0.0, p_nb=1.0, p_w=1.0)
    t = d.mean() / np.sqrt((1 / n + 0.25) * d.var(ddof=1))
    try: pw = stats.wilcoxon(d, zero_method="zsplit").pvalue
    except Exception: pw = 1.0
    return dict(diff=float(d.mean()), p_nb=float(2 * stats.t.sf(abs(t), n - 1)), p_w=float(pw))


OUT = {"default": agg([dict(default_stats(r), cov_m=1, cov_b=1) for r in res])}
base = [default_stats(r) for r in res]
cs = {}; tests = {}
for model in ("stack", "svm"):
    for a in ALPHAS:
        rows = [fold_stats(model, a, r) for r in res]; cs[(model, a)] = rows
        OUT[f"{model}_conf_{a}"] = agg(rows)
for a in ALPHAS:
    rows = [band_stats(a, r) for r in res]; OUT[f"stack_band_{a}"] = agg(rows)
    tests[f"band_vs_conf_{a}_missed"] = nb([x["missed"] for x in rows], [x["missed"] for x in cs[("stack", a)]])
    tests[f"band_vs_conf_{a}_fa"] = nb([x["fa"] for x in rows], [x["fa"] for x in cs[("stack", a)]])
    for k in ("missed", "fa"):
        tests[f"conf_{a}_vs_default_{k}"] = nb([x[k] for x in cs[("stack", a)]], [x[k] for x in base])
OUT["tests"] = tests
json.dump(OUT, open("conformal.json", "w"), indent=1)

print(f"{'model':18s} {'alpha':>5s} {'covM':>6s} {'covB':>6s} {'defer%':>6s} {'missed':>6s} {'FA':>6s} {'deferred':>8s} {'(M,B)':>10s} {'autoAcc':>7s}")
print(f"{'default t=0.5':18s} {'-':>5s} {'-':>6s} {'-':>6s} {0:6.1f} {OUT['default']['missed']:6.1f} {OUT['default']['fa']:6.1f} {0:8.1f}")
for model in ("stack", "svm"):
    for a in ALPHAS:
        o = OUT[f"{model}_conf_{a}"]
        print(f"{model+' conformal':18s} {a:5.2f} {o['cov_m']:6.1f} {o['cov_b']:6.1f} {o['defer_pct']:6.1f} {o['missed']:6.1f} {o['fa']:6.1f} {o['defer']:8.1f} {o['defer_m']:5.1f},{o['defer_b']:4.1f} {o['auto_acc']:7.1f}")
for a in ALPHAS:
    o = OUT[f"stack_band_{a}"]
    print(f"{'stack band':18s} {a:5.2f} {'':6s} {'':6s} {o['defer_pct']:6.1f} {o['missed']:6.1f} {o['fa']:6.1f} {o['defer']:8.1f}")
print("\npaired tests (per-fold; diff, corrected p, wilcoxon p)")
for k, v in tests.items():
    print(f"{k:34s} diff={v['diff']:+.3f}  p_nb={v['p_nb']:.3f}  p_w={v['p_w']:.4f}")

# ---------------------------------------------------------------- Fig. 4 of the paper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.0, 4.0))
x = np.arange(len(ALPHAS))
for off, key, lab, col in ((-0.27, "missed", "Missed malignant", "#D55E00"),
                           (0.0, "fa", "False alarms", "#0072B2"),
                           (0.27, "defer", "Deferred to pathologist", "#999999")):
    vals = [OUT[f"stack_conf_{a}"][key] for a in ALPHAS]
    bars = ax.bar(x + off, vals, 0.27, label=lab, color=col)
    ax.bar_label(bars, labels=[f"{v:.1f}".rstrip("0").rstrip(".") for v in vals], fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([str(a) for a in ALPHAS])
ax.set_xlabel("Conformal error level α"); ax.set_ylabel("Cases per 569 patients")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("fig_conformal.png", dpi=220); plt.close(fig)
