"""Compares every table entry and test statistic printed in the paper with the code's output.
Run after run_all.sh. A value passes if it equals the paper's printed value after rounding to the
number of decimals the paper uses (tolerance = half a unit of the last printed digit)."""
import json

A = json.load(open("analysis.json")); H = json.load(open("holdout.json")); C = json.load(open("conformal.json"))
rows, bad = 0, []


def chk(name, got, want, dec):
    global rows
    rows += 1
    tol = 0.5 * 10 ** (-dec) + 1e-9
    if abs(got - want) > tol:
        bad.append((name, round(got, dec + 2), want))


# ---- Table I (percent) ----
for key, ref in (("acc_own", (92.8, 5.4, 69.3, 82.5, 94.7, 98.2, 100.0, 23.5)),
                 ("acc_train", (97.5, 1.2, 91.2, 95.6, 97.4, 99.1, 100.0, 71.0))):
    for nm, w in zip(("mean", "sd", "min", "p5", "median", "p95", "max"), ref[:7]):
        chk(f"T1 {key} {nm}", 100 * H[key][nm], w, 1)
chk("T1 own >=97%", 100 * H["frac_ge_97"], 23.5, 1); chk("T1 train >=97%", 100 * H["frac_ge_97_train"], 71.0, 1)

# ---- Table II ----
T2 = {"svm_own": (92.2, 4.6, 97.6, 3.6, 89.0, 8.0, 5.2, 39.2), "svm_train": (97.3, 1.2, 95.2, 2.7, 98.6, 1.2, 10.2, 5.0),
      "svm_platt": (97.3, 1.2, 95.9, 2.5, 98.1, 1.4, 8.6, 6.8), "stack_raw": (97.3, 1.7, 96.0, 3.1, 98.1, 1.7, 8.6, 6.8),
      "stack_cal": (97.3, 1.7, 96.0, 3.1, 98.2, 1.7, 8.6, 6.6), "stack_cal_s98": (93.2, 3.3, 98.0, 2.6, 90.4, 5.9, 4.2, 34.4)}
PE = {"svm_own": "svm_own", "svm_train": "svm_train", "svm_platt": "svm_platt@.5", "stack_raw": "stack_raw@.5",
      "stack_cal": "stack_cal@.5", "stack_cal_s98": "stack_s0.98"}
for k, w in T2.items():
    m = A["main"][k]
    for i, (nm, j) in enumerate((("acc", 0), ("sens", 2), ("spec", 4))):
        chk(f"T2 {k} {nm} mean", 100 * m[nm][0], w[j], 1); chk(f"T2 {k} {nm} sd", 100 * m[nm][1], w[j + 1], 1)
    chk(f"T2 {k} missed", A["pooled_err"][PE[k]][0], w[6], 1); chk(f"T2 {k} FA", A["pooled_err"][PE[k]][1], w[7], 1)

# ---- Table III ----
T3 = {"Stack, calibrated": (.9955, .0767, .0463, .0201, .0074), "Stack, uncalibrated": (.9955, .0785, .0525, .0204, .0083),
      "SVM + Platt": (.9946, .0824, .0328, .0215, .0121), "Average of six base learners": (.9956, .0858, .0272, .0220, .0244),
      "SVM (base)": (.9960, .0717, .0311, .0191, .0093), "Logistic regression": (.9943, .0857, .0314, .0225, .0180),
      "Random forest": (.9922, .1191, .0281, .0316, .0367), "Gradient boosting": (.9917, .1106, .0517, .0315, .0104),
      "k-NN": (.9897, .1397, .0639, .0333, .0247), "MLP": (.9948, .0936, .0685, .0241, .0136)}
for k, w in T3.items():
    p = A["prob"][k]
    for nm, got, want in (("AUC", p["auc"][0], w[0]), ("LL", p["ll"][0], w[1]), ("LL sd", p["ll"][1], w[2]),
                          ("Brier", p["brier"][0], w[3]), ("ECE", p["ece"][0], w[4])):
        chk(f"T3 {k} {nm}", got, want, 4)

# ---- Table IV ----
T4 = {"stack_cal@.5": (8.6, 6.6, 95.9), "stack_s0.95": (8.4, 7.4, 96.0), "stack_s0.97": (6.4, 12.6, 97.0),
      "stack_s0.98": (4.2, 34.4, 98.0), "stack_s0.99": (2.0, 72.8, 99.1), "stack_s1.00": (0.8, 147.8, 99.6),
      "svm_own": (5.2, 39.2, 97.5), "svm_train": (10.2, 5.0, 95.2)}
for k, w in T4.items():
    m, f = A["pooled_err"][k]
    chk(f"T4 {k} missed", m, w[0], 1); chk(f"T4 {k} FA", f, w[1], 1); chk(f"T4 {k} sens", 100 * (1 - m / 212), w[2], 1)

# ---- Table V ----
T5 = {"SVM grid, test-set scaling [2], t=0.5": (7.80, 8.72, 9.63, 11.46, 16.03, 25.17),
      "SVM grid, train-set scaling, t=0.5": (2.67, 4.46, 6.26, 9.84, 18.80, 36.73),
      "Stack + CFR-P (uncalibrated), t=1/(1+r)": (2.71, 4.32, 5.45, 7.94, 12.09, 20.28),
      "Stack + CFR-P + calibration, t=0.5": (2.67, 4.18, 5.69, 8.72, 16.27, 31.39),
      "Stack + CFR-P + calibration, t=1/(1+r)": (2.67, 4.36, 5.52, 7.70, 12.13, 20.18),
      "SVM + Platt, t=1/(1+r)": (2.71, 4.64, 5.73, 7.91, 12.16, 15.82),
      "Stack + calibration, sens>=0.98": (6.78, 7.52, 8.26, 9.74, 13.43, 20.81)}
for k, w in T5.items():
    for q, x in zip((1, 2, 3, 5, 10, 20), w):
        chk(f"T5 {k} r={q}", A["cost"][k][str(q)][0], x, 2)

# ---- Table VI (coverage M, B, deferral %, missed, FA, deferred) ----
T6 = {"stack_conf_0.01": (99.6, 99.2, 27.3, 0.8, 3.0, 155.4), "stack_conf_0.02": (98.4, 97.8, 8.2, 3.4, 7.8, 46.4),
      "stack_conf_0.05": (95.8, 95.1, 2.8, 5.0, 5.6, 16.0), "stack_conf_0.1": (91.2, 91.0, 8.2, 3.8, 0.4, 46.6),
      "svm_conf_0.01": (99.3, 98.9, 33.2, 1.4, 4.0, 188.8), "svm_conf_0.02": (98.3, 97.6, 5.6, 3.6, 8.4, 31.6),
      "svm_conf_0.05": (95.3, 95.0, 2.8, 4.6, 7.0, 16.2), "svm_conf_0.1": (89.5, 91.0, 9.0, 2.8, 0.2, 51.4)}
for k, w in T6.items():
    o = C[k]
    for nm, got, want in (("covM", o["cov_m"], w[0]), ("covB", o["cov_b"], w[1]), ("defer%", o["defer_pct"], w[2]),
                          ("missed", o["missed"], w[3]), ("FA", o["fa"], w[4]), ("deferred", o["defer"], w[5])):
        chk(f"T6 {k} {nm}", got, want, 1)
chk("T6 default missed", C["default"]["missed"], 8.6, 1); chk("T6 default FA", C["default"]["fa"], 6.6, 1)
chk("text: deferred malignant @0.05", C["stack_conf_0.05"]["defer_m"], 4.0, 0); chk("text: deferred benign @0.05", C["stack_conf_0.05"]["defer_b"], 12.0, 0)
chk("text: auto accuracy @0.05", C["stack_conf_0.05"]["auto_acc"], 98.1, 1)
chk("text: band missed @0.05", C["stack_band_0.05"]["missed"], 6.6, 1); chk("text: band FA @0.05", C["stack_band_0.05"]["fa"], 2.8, 1)

# ---- Table VII ----
T7 = {"full": (12.8, 0.4, 97.3, .0767, .0201, .0074), "noprune": (19.4, 25.4, 97.5, .0816, .0200, .0102),
      "anova_only": (12.4, 0.1, 98.1, .0665, .0164, .0089), "all30": (30.0, 26.0, 97.6, .0737, .0182, .0097)}
LAB = {"full": "Stack, calibrated", "noprune": "Ablation: no pruning", "anova_only": "Ablation: ANOVA-F ranking only", "all30": "Ablation: all 30 features"}
for k, w in T7.items():
    p = A["prob"][LAB[k]]
    chk(f"T7 {k} features", A["k_feats"][k], w[0], 1)
    if k in A["redundancy"]: chk(f"T7 {k} pairs>0.9", A["redundancy"][k][1], w[1], 1)
    chk(f"T7 {k} acc", 100 * p["acc"][0], w[2], 1); chk(f"T7 {k} LL", p["ll"][0], w[3], 4)
    chk(f"T7 {k} Brier", p["brier"][0], w[4], 4); chk(f"T7 {k} ECE", p["ece"][0], w[5], 4)
chk("k=8 folds", A["k_counts"].get("8", 0), 3, 0); chk("k=12 folds", A["k_counts"].get("12", 0), 11, 0); chk("k=15 folds", A["k_counts"].get("15", 0), 11, 0)

# ---- p-values and paired differences quoted in the text ----
T = A["tests"]; CT = C["tests"]
for nm, got, want in (
        ("acc stack vs svm_own p", T["acc: stack_cal vs svm_own"]["p_nb"], .047), ("acc stack vs svm_train p", T["acc: stack_cal vs svm_train"]["p_nb"], 1.00),
        ("acc stack vs svm_platt p", T["acc: stack_cal vs svm_platt"]["p_nb"], .97), ("LL stack vs svm_platt p", T["ll: stack_cal vs svm_platt"]["p_nb"], .68),
        ("LL cal vs uncal p", T["ll: stack_cal vs stack_raw"]["p_nb"], .66), ("LL vs base svm p", T["ll: full vs base svm"]["p_nb"], .69),
        ("fn s98 vs svm_train p", T["fn: s98 vs svm_train"]["p_nb"], .012), ("fn s98 vs stack@.5 p", T["fn: s98 vs stack@.5"]["p_nb"], .105),
        ("LL full vs noprune p", T["ll: full vs noprune"]["p_nb"], .69), ("LL full vs all30 p", T["ll: full vs all30"]["p_nb"], .73),
        ("LL full vs anova p (corrected)", T["ll: full vs anova_only"]["p_nb"], .34), ("LL full vs anova p (Wilcoxon)", T["ll: full vs anova_only"]["p_wilcoxon"], .011),
        ("conf 0.05 missed p", CT["conf_0.05_vs_default_missed"]["p_nb"], .060), ("conf 0.05 FA p", CT["conf_0.05_vs_default_fa"]["p_nb"], .70),
        ("conf 0.01 missed p", CT["conf_0.01_vs_default_missed"]["p_nb"], .020), ("band vs conf missed p", CT["band_vs_conf_0.05_missed"]["p_nb"], .35),
        ("band vs conf FA p", CT["band_vs_conf_0.05_fa"]["p_nb"], .16)):
    chk("p: " + nm, got, want, 3 if want < .1 else 2)
chk("diff conf 0.05 missed per fold", CT["conf_0.05_vs_default_missed"]["diff"], -0.72, 2); chk("diff conf 0.01 missed per fold", CT["conf_0.01_vs_default_missed"]["diff"], -1.56, 2)

print(f"{rows - len(bad)} of {rows} numbers match the paper")
for b in bad: print("  MISMATCH", b[0], "code =", b[1], "paper =", b[2])
