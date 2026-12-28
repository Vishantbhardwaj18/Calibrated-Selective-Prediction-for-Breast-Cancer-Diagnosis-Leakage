import warnings, time, pickle, sys
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import PowerTransformer, MinMaxScaler
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold,
                                     GridSearchCV, cross_val_predict)
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore")

S_LIST = [0.95, 0.97, 0.98, 0.99, 1.00]
R_LIST = [1, 2, 3, 5, 10, 20]
K_GRID = [6, 8, 10, 12, 15, 20]
BASE_NAMES = ["svm", "logreg", "rf", "gb", "knn", "mlp"]
L1_RS = 1         # fixed random_state of the L1 scorer's liblinear solver (makes the run deterministic); None -> fold seed


def load():
    d = load_breast_cancer()
    X = d.data.astype(float)
    y = (d.target == 0).astype(int)          # malignant = 1
    return X, y, list(d.feature_names)


def make_base(name, seed):
    if name == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed)
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    if name == "gb":
        return GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1,
                                          random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=15, weights="distance")
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=600,
                             random_state=seed)


def logit_score(model, name, X):
    if name in ("svm", "logreg"):
        return model.decision_function(X)
    p = np.clip(model.predict_proba(X)[:, 1], 0.01, 0.99)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- CFR-P
def scorer_ranks(Xs, y, seed, scorers):
    ranks = []
    if "f" in scorers:
        ranks.append(rankdata(-f_classif(Xs, y)[0]))
    if "mi" in scorers:
        ranks.append(rankdata(-mutual_info_classif(Xs, y, n_neighbors=3, random_state=seed)))
    if "l1" in scorers:
        m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=2000,
                               random_state=seed if L1_RS is None else L1_RS).fit(Xs, y)
        ranks.append(rankdata(-np.abs(m.coef_[0])))
    if "rf" in scorers:
        m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xs, y)
        ranks.append(rankdata(-m.feature_importances_))
    return np.mean(ranks, axis=0)


def ordered_subset(Xs, y, seed, scorers=("f", "mi", "l1", "rf"), prune=True, thr=0.90):
    cr = scorer_ranks(Xs, y, seed, scorers)
    order = np.argsort(cr, kind="stable")
    if not prune:
        return list(order)
    corr = np.abs(spearmanr(Xs).correlation)
    kept = []
    for j in order:
        if all(corr[j, i] < thr for i in kept):
            kept.append(j)
    return kept


def choose_k(Xs, y, cand, seed):
    ks = [k for k in K_GRID if k <= len(cand)]
    if not ks:
        return len(cand)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    losses = []
    for k in ks:
        Z = Xs[:, cand[:k]]
        l = []
        for m in (LogisticRegression(C=1.0, max_iter=2000),
                  SVC(kernel="rbf", probability=True, random_state=seed)):
            p = cross_val_predict(m, Z, y, cv=cv, method="predict_proba")[:, 1]
            l.append(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
        losses.append(np.mean(l))
    losses = np.array(losses)
    ok = np.where(losses <= losses.min() * 1.01)[0]
    return ks[ok[0]]


def sens_threshold(p, y, s):
    pm = np.sort(p[y == 1])[::-1]
    need = int(np.ceil(s * len(pm)))
    return float(min(0.5, pm[need - 1]))


# ---------------------------------------------------------------- Stack
class Stack:
    def __init__(self, seed=0, scorers=("f", "mi", "l1", "rf"), prune=True, select=True):
        self.seed, self.scorers, self.prune, self.select = seed, scorers, prune, select

    def fit(self, X, y):
        sd = self.seed
        self.pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(X)
        Xs = self.pt.transform(X)
        if self.select:
            cand = ordered_subset(Xs, y, sd, self.scorers, self.prune)
            self.k = choose_k(Xs, y, cand, sd)
            self.idx = list(cand[:self.k])
        else:
            self.idx = list(range(X.shape[1])); self.k = len(self.idx)
        Z = Xs[:, self.idx]
        n = len(y)
        F = np.zeros((n, len(BASE_NAMES)))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
            for j, nm in enumerate(BASE_NAMES):
                m = make_base(nm, sd).fit(Z[tr], y[tr])
                F[va, j] = logit_score(m, nm, Z[va])
        cf = np.zeros(n)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd + 1).split(F, y):
            mt = LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], y[tr])
            cf[va] = mt.decision_function(F[va])
        self.cal = LogisticRegression(C=1e6, max_iter=2000).fit(cf.reshape(-1, 1), y)
        self.meta = LogisticRegression(C=1.0, max_iter=2000).fit(F, y)
        pcf = self.cal.predict_proba(cf.reshape(-1, 1))[:, 1]
        self.thr = {s: sens_threshold(pcf, y, s) for s in S_LIST}
        self.pcf, self.ytr = pcf, y            # cross-fitted calibrated training probabilities (conformal calibration set)
        self.bases = [make_base(nm, sd).fit(Z, y) for nm in BASE_NAMES]
        return self

    def predict(self, X):
        Z = self.pt.transform(X)[:, self.idx]
        F = np.column_stack([logit_score(m, nm, Z) for m, nm in zip(self.bases, BASE_NAMES)])
        raw = self.meta.decision_function(F)
        out = {"p_cal": self.cal.predict_proba(raw.reshape(-1, 1))[:, 1],
               "p_raw": sigmoid(raw)}
        for m, nm in zip(self.bases, BASE_NAMES):
            out["base_" + nm] = m.predict_proba(Z)[:, 1]
        out["p_avg"] = np.mean([out["base_" + nm] for nm in BASE_NAMES], axis=0)
        return out


# ---------------------------------------------------------------- SVM baselines
GRID = {"C": [0.1, 1, 10, 100], "gamma": [1, 0.1, 0.01, 0.001]}


def svm_baselines(Xtr, ytr, Xte, seed):
    sc = MinMaxScaler().fit(Xtr)
    gs = GridSearchCV(SVC(kernel="rbf"), GRID, cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                      scoring="accuracy").fit(sc.transform(Xtr), ytr)
    best = gs.best_params_
    rng = Xte.max(0) - Xte.min(0)
    Xte_own = (Xte - Xte.min(0)) / rng            # test set scaled with its own statistics
    pred_own = gs.predict(Xte_own)
    pred_tr = gs.predict(sc.transform(Xte))
    pl = SVC(kernel="rbf", probability=True, random_state=seed, **best).fit(sc.transform(Xtr), ytr)
    pcf = cross_val_predict(SVC(kernel="rbf", probability=True, random_state=seed, **best), sc.transform(Xtr), ytr,
                            cv=StratifiedKFold(5, shuffle=True, random_state=seed + 1), method="predict_proba")[:, 1]
    return {"svm_pcf": pcf, "svm_own_pred": pred_own, "svm_train_pred": pred_tr,
            "svm_platt": pl.predict_proba(sc.transform(Xte))[:, 1], "svm_best": best}


VARIANTS = {
    "full": dict(),
    "noprune": dict(prune=False),
    "anova_only": dict(scorers=("f",)),
    "all30": dict(select=False),
}


def run_fold(f, X, y, tr, te, variants=VARIANTS, with_svm=True):
    seed = 100 + f
    rec = {"fold": f, "repeat": f // 5, "te": te, "y_te": y[te], "seed": seed}
    for vn, kw in variants.items():
        m = Stack(seed, **kw).fit(X[tr], y[tr])
        rec[vn] = m.predict(X[te])
        rec[vn + "_thr"] = m.thr
        rec[vn + "_idx"] = m.idx
        if vn == "full":
            rec["k"] = m.k
            rec["full_pcf"], rec["ytr"] = m.pcf, m.ytr
            if rec["repeat"] == 0:       # permutation importance on the held-out fold
                rng = np.random.RandomState(seed)
                Zt = m.pt.transform(X[te])
                base = log_loss(y[te], np.clip(rec["full"]["p_cal"], 1e-6, 1 - 1e-6))
                imp = {}
                for j in m.idx:
                    d = []
                    for _ in range(5):
                        Zp = Zt.copy(); Zp[:, j] = rng.permutation(Zp[:, j])
                        Xp = m.pt.inverse_transform(Zp)
                        pp = m.predict(Xp)["p_cal"]
                        d.append(log_loss(y[te], np.clip(pp, 1e-6, 1 - 1e-6)) - base)
                    imp[j] = float(np.mean(d))
                rec["perm_imp"] = imp
    if with_svm:
        rec.update(svm_baselines(X[tr], y[tr], X[te], seed))
    return rec


def run(n_repeats=5, out="results.pkl", max_folds=None, variants=VARIANTS):
    X, y, names = load()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=2026)
    res = []
    t0 = time.time()
    for f, (tr, te) in enumerate(rskf.split(X, y)):
        if max_folds and f >= max_folds:
            break
        rec = run_fold(f, X, y, tr, te, variants)
        res.append(rec)
        print(f"fold {f} done, {time.time()-t0:.0f}s, k={rec['k']}", flush=True)
        pickle.dump({"res": res, "names": names, "y": y}, open(out, "wb"))
    return res


if __name__ == "__main__":
    # usage: python3 cfrp.py [max_folds (0 = all 25)] [output.pkl]
    nf = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run(n_repeats=5, max_folds=nf, out=sys.argv[2] if len(sys.argv) > 2 else "results.pkl")
