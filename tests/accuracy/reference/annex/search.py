"""Hyperparameter search (Proving scientific accuracy §3.3): every candidate scored by scikit-learn on SpinoML's
folds (the same rows; folds are verified separately by protocol.*). Grid: sklearn.model_selection.GridSearchCV
(ParameterGrid order, mean and sample standard deviation of the fold scores, best index with first-wins ties).
Random: SpinoML's drawn candidates (injected) scored the same way, plus the draws' distribution
(KS against scipy.stats.uniform / loguniform, p ≥ 0.01, and for a list without replacement)."""
import json, sys
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, accuracy_score

NAMES = {"alpha": "alpha", "fitIntercept": "fit_intercept", "C": "C", "nNeighbors": "n_neighbors", "weights": "weights"}


def model(algo, fixed):
    if algo == "ridge":
        return Ridge()
    if algo == "lasso":
        return Lasso(tol=1e-12, max_iter=1_000_000)
    if algo == "logistic_regression":
        return LogisticRegression(tol=1e-12, max_iter=10_000)
    if algo == "knn_regressor":
        return KNeighborsRegressor()
    if algo == "knn_classifier":
        return KNeighborsClassifier()
    raise ValueError(algo)


def score_all(c, cands):
    X = np.array(c["X"], float)
    y = np.array(c["y"])
    cv = [(np.array(f["train"]), np.array(f["test"])) for f in c["folds"]]
    clf = c["algo"] in ("logistic_regression", "knn_classifier")
    if c.get("grid"):
        grid = {NAMES[k]: v for k, v in c["grid"].items()}
        m = GridSearchCV(model(c["algo"], {}), grid, cv=cv, scoring="accuracy" if clf else "r2").fit(X, y)
        k = len(cv)
        return m.cv_results_["mean_test_score"].tolist() + (m.cv_results_["std_test_score"] * np.sqrt(k / (k - 1))).tolist() + [int(m.best_index_)]
    means, stds = [], []
    for p in cands:
        s = []
        for tr, te in cv:
            mm = model(c["algo"], {}).set_params(**{NAMES[k]: v for k, v in p.items()}).fit(X[tr], y[tr])
            s.append(accuracy_score(y[te], mm.predict(X[te])) if clf else r2_score(y[te], mm.predict(X[te])))
        means.append(float(np.mean(s)))
        stds.append(float(np.std(s, ddof=1)))
    best = int(np.argmax(means))
    return means + stds + [best]


def one(item, c):
    if c.get("draws") is not None:
        d = c["draws"]
        out = []
        for k, dim in c["space"].items():
            v = np.array([x[k] for x in d])
            if dim["kind"] == "uniform":
                out.append(1 if stats.kstest(v, stats.uniform(dim["low"], dim["high"] - dim["low"]).cdf).pvalue >= 0.01 else 0)
            elif dim["kind"] == "log_uniform":
                out.append(1 if stats.kstest(v, stats.loguniform(dim["low"], dim["high"]).cdf).pvalue >= 0.01 else 0)
            else:
                vals = dim["values"]
                cnt = np.array([np.sum(v == x) for x in vals])
                out.append(1 if stats.chisquare(cnt).pvalue >= 0.01 else 0)
        return out
    return score_all(c, c.get("candidates"))


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
