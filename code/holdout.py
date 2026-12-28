import json, numpy as np, warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from cfrp import load, GRID

warnings.filterwarnings("ignore")
X, y, _ = load()
own, trn, fn_own, fn_trn = [], [], [], []
for seed in range(200):
    # unstratified 80/20 split, as in a typical notebook
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    sc = MinMaxScaler().fit(Xtr)
    gs = GridSearchCV(SVC(kernel="rbf"), GRID,
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed)).fit(sc.transform(Xtr), ytr)
    rng = Xte.max(0) - Xte.min(0)
    p1 = gs.predict((Xte - Xte.min(0)) / rng)        # test set scaled with its own statistics
    p2 = gs.predict(sc.transform(Xte))               # test set scaled with training statistics
    own.append((p1 == yte).mean()); trn.append((p2 == yte).mean())
    fn_own.append(int(((p1 == 0) & (yte == 1)).sum())); fn_trn.append(int(((p2 == 0) & (yte == 1)).sum()))


def s(a):
    a = np.array(a)
    return dict(mean=a.mean(), sd=a.std(ddof=1), min=a.min(), p5=np.percentile(a, 5),
                median=np.median(a), p95=np.percentile(a, 95), max=a.max())


out = {"n_splits": 200, "acc_own": s(own), "acc_train": s(trn), "fn_own": s(fn_own), "fn_train": s(fn_trn),
       "frac_ge_97": float((np.array(own) >= .97).mean()),
       "frac_ge_97_train": float((np.array(trn) >= .97).mean()),
       "range_own_pp": float(100 * (max(own) - min(own)))}
json.dump(out, open("holdout.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
