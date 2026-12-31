"""New data, from the file to the answers of a model, calculated without SpinoML: pandas reads the same two files, scikit-learn
prepares them (what is learned comes from the training file only), trains the same model, and predicts. Three things that Python
cannot do alike (random draws) start from the model file of SpinoML: its trees, its weights before the training, its coefficients."""
import json, struct, sys, warnings
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer, RobustScaler, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")
d = json.load(sys.stdin)
T, N = pd.read_csv(d["train"]), pd.read_csv(d["new"])
NUM, CAT = ["age", "income", "visits", "rate"], ["city", "plan"]
F = {k: json.loads(v) for k, v in d["files"].items()}
state = lambda k: F[k]["algorithmState"]["state"]


def both(transformer, columns):
    """Learned on the training rows, applied to the training rows and to the new ones."""
    transformer.fit(T[columns])
    return transformer.transform(T[columns]), transformer.transform(N[columns])


def side(*parts):
    return tuple(np.hstack([np.asarray(p[k], float).reshape(len(t), -1) for p in parts]) for k, t in enumerate([T, N]))


def then(transformer, pair):
    transformer.fit(pair[0])
    return transformer.transform(pair[0]), transformer.transform(pair[1])


def hot(columns=CAT):
    # A class never seen in the training, or a missing one: 0 in every column.
    classes = [sorted(T[c].dropna().unique()) for c in columns]
    return both(OneHotEncoder(categories=classes, handle_unknown="ignore", sparse_output=False), columns)


filled = both(SimpleImputer(strategy="median"), NUM)
X, Xn = side(then(StandardScaler(), filled), hot())


# ── The 14 models ──
def nodes_of(flat, words):
    for i in range(0, len(flat), words):
        head = struct.pack("<2d", *[float("nan") if v is None else v for v in flat[i:i + 2]])
        yield (*struct.unpack("<4i", head), *flat[i + 2:i + words]) if flat[i] is not None else (-1, -1, -1, 0, *flat[i + 2:i + words])


def leaf(nodes, root, x):
    i, depth = root, 0
    while nodes[i][1] >= 0:
        i, depth = (nodes[i][1] if x[nodes[i][0]] <= nodes[i][4] else nodes[i][2]), depth + 1
    return i, depth


def forest(name):
    s = state(name)
    nodes, k, p = list(nodes_of(s["nodes"], 4)), s["nClasses"], np.array(s["classProbs"], float)
    at = [[leaf(nodes, r, x)[0] for r in s["treeRoots"]] for x in Xn]
    return [np.mean([p[i * k:(i + 1) * k] for i in row], axis=0).tolist() if k else float(np.mean([nodes[i][5] for i in row])) for row in at]


def isolation():
    s = state("IsolationForest")
    raw = s["nodes"]
    nodes = []
    for i in range(0, len(raw), 3):
        a, b, _ = [float("nan") if v is None else v for v in raw[i:i + 3]]
        f, l, r, n = struct.unpack("<4i", struct.pack("<2d", a, b)) if raw[i] is not None else (-1, -1, *struct.unpack("<2i", struct.pack("<d", b)))
        nodes.append((f, l, r, n, raw[i + 2]))
    c = lambda n: 0.0 if n <= 1 else 1.0 if n == 2 else 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n
    out = []
    for x in Xn:
        h = []
        for r in s["treeRoots"]:
            i, depth = leaf(nodes, r, x)
            h.append(depth + c(nodes[i][3]))
        out.append(2.0 ** (-np.mean(h) / c(s["maxSamples"])))
    return out


def network():
    """The same weights before the training, then full-batch Adam on the squared error, in NumPy."""
    s, m = state("MLP before the training"), d["mlp"]
    w, off, P = s["widths"], 0, []
    for a, b in zip(w, w[1:]):
        P += [np.array(s["params"][off:off + a * b]).reshape(b, a).copy(), np.array(s["params"][off + a * b:off + a * b + b]).copy()]
        off += a * b + b
    y = T["stars"].to_numpy(float).reshape(-1, 1)
    M, V = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    L = len(w) - 1
    def forward(x):
        h = [x]
        for k in range(L):
            z = h[-1] @ P[2 * k].T + P[2 * k + 1]
            h.append(np.tanh(z) if k < L - 1 else z)
        return h
    for t in range(1, m["epochs"] + 1):
        h = forward(X)
        g = 2 * (h[-1] - y) / len(y)
        grads = [None] * len(P)
        for k in range(L - 1, -1, -1):
            grads[2 * k], grads[2 * k + 1] = g.T @ h[k], g.sum(axis=0)
            g = (g @ P[2 * k]) * (1 - h[k] ** 2) if k else None
        for i, q in enumerate(grads):
            M[i], V[i] = .9 * M[i] + .1 * q, .999 * V[i] + .001 * q * q
            P[i] -= m["learningRate"] * (M[i] / (1 - .9 ** t)) / (np.sqrt(V[i] / (1 - .999 ** t)) + 1e-8)
    return forward(Xn)[-1].ravel()


def groups():
    """From the centres that SpinoML found, scikit-learn moves nothing, and 50 starts of its own find nothing better."""
    ours = np.array(state("KMeans")["centers"]).reshape(3, -1)
    there = KMeans(3, init=ours, n_init=1, tol=0).fit(X)
    best = KMeans(3, n_init=50, tol=0, random_state=0).fit(X)
    return dict(distance=float(np.abs(ours - there.cluster_centers_).max()), better=float(max(0, 1 - best.inertia_ / there.inertia_)), predictions=there.predict(Xn).tolist())


def trees(make, target, call="predict"):
    """scikit-learn draws one of the splits that are equally good: this data has none, so there is one right answer."""
    answers = [flat(getattr(make(random_state=s).fit(X, target), call)(Xn)) for s in range(4)]
    assert max(np.abs(np.subtract(a, answers[0])).max() for a in answers) < 1e-9, "scikit-learn does not agree with itself"
    return answers[0]


y, label, yes = T["spent"], T["group"], T["buys"] == "yes"
flat = lambda v: np.asarray(v, float).tolist()
fit = lambda m, target, call="predict": flat(getattr(m.fit(X, target), call)(Xn))
steady = dict(n_estimators=3, bootstrap=False, max_features=1.0, max_depth=6, min_samples_leaf=20)
# The exact optimum: lbfgs stops 1e-7 before it.
logistic = dict(C=1, tol=1e-13, max_iter=10**5, solver="newton-cholesky")
models = {
    "LinearRegression": fit(LinearRegression(), y),
    "Ridge": fit(Ridge(2.0), y),
    "Lasso": fit(Lasso(0.5, tol=1e-14, max_iter=10**6), y),
    "LogisticRegression": fit(LogisticRegression(**logistic), label, "predict_proba"),
    "RandomForestRegressor": trees(lambda **k: RandomForestRegressor(**steady, **k), y),
    "RandomForestClassifier": trees(lambda **k: RandomForestClassifier(**steady, **k), label, "predict_proba"),
    "GradientBoostingRegressor": trees(lambda **k: GradientBoostingRegressor(min_samples_leaf=20, **k), y),
    "GradientBoostingClassifier": trees(lambda **k: GradientBoostingClassifier(min_samples_leaf=20, **k), yes, "predict_proba"),
    "CalibratedClassifier": fit(CalibratedClassifierCV(LogisticRegression(**logistic), method="sigmoid", cv=StratifiedKFold(5)), yes, "predict_proba"),
    "DummyRegressor": fit(DummyRegressor(), y),
    "DummyClassifier": fit(DummyClassifier(strategy="prior"), label, "predict_proba"),
    "MLP": flat(network()),
    "KMeans": groups(),
    "IsolationForest": isolation(),
    "RandomForestRegressor, with chance": forest("RandomForestRegressor, with chance"),
    "RandomForestClassifier, with chance": forest("RandomForestClassifier, with chance"),
}


# ── The 15 preparations that learn values ──
def ridge(pair, name=None):
    A, B = pair
    if name:  # the training rows get values drawn at random: the coefficients of SpinoML, on the new rows prepared here
        s = state(name)
        return flat(B @ np.array(s["coef"]) + s["intercept"])
    return flat(Ridge(1.0).fit(A, y).predict(B))


def quantile_bins(columns, k=5):
    out = [[], []]
    for c in columns:
        e = np.unique(np.quantile(filled[0][:, NUM.index(c)], np.linspace(0, 1, k + 1)))
        for j in (0, 1): out[j].append(np.clip(np.searchsorted(e[1:-1], filled[j][:, NUM.index(c)], side="right"), 0, len(e) - 2))
    return tuple(np.column_stack(o) for o in out)


def rare():
    kept = T["city"].value_counts()
    kept = set(kept[kept >= 10].index)
    a, b = [t["city"].map(lambda v: v if v in kept or pd.isna(v) else "Other") for t in (T, N)]
    classes = sorted(a.dropna().unique())
    return tuple(np.column_stack([(t == c).to_numpy(float) for c in classes]) for t in (a, b))


def capped(columns):
    out = [filled[0].copy(), filled[1].copy()]
    for c in columns:
        j = NUM.index(c)
        a, b = np.quantile(filled[0][:, j], [.25, .75])
        for o in out: o[:, j] = np.clip(o[:, j], a - 1.5 * (b - a), b + 1.5 * (b - a))
    return tuple(out)


def correlated():
    names = [*NUM, "tax"]
    pair = both(SimpleImputer(strategy="median"), names)
    r = np.corrcoef(np.column_stack([pair[0], y]).T)
    a, b = names.index("income"), names.index("tax")
    assert abs(r[a, b]) > .95 and max(abs(r[i, j]) for i in range(5) for j in range(i)  if {i, j} != {a, b}) < .95
    out = b if abs(r[a, -1]) >= abs(r[b, -1]) else a
    return tuple(np.delete(p, out, axis=1) for p in pair)


def grouped_income():
    m = pd.Series(filled[0][:, 1]).groupby(T["city"]).mean()
    a, b = [t["city"].map(m).to_numpy(float) for t in (T, N)]
    fill = np.nanmean(a)
    return tuple(np.where(np.isnan(v), fill, v) for v in (a, b))


def imputed_by_group():
    m, whole = T.groupby("city")["income"].median(), T["income"].median()
    out = []
    for t, p in zip((T, N), filled):
        v = t["income"].fillna(t["city"].map(m)).fillna(whole)
        q = p.copy(); q[:, 1] = v; out.append(q)
    return tuple(out)


order = [sorted(T[c].dropna().unique()) for c in CAT]
preparations = {
    "impute_simple": ridge(both(SimpleImputer(strategy="mean"), NUM)),
    "impute_knn": ridge(both(KNNImputer(n_neighbors=5), NUM)),
    "impute_group": ridge(imputed_by_group()),
    "scale_standard": ridge(then(StandardScaler(), filled)),
    "scale_minmax": ridge(then(MinMaxScaler(), filled)),
    "scale_robust": ridge(then(RobustScaler(), filled)),
    "yeo_johnson": ridge(then(PowerTransformer("yeo-johnson"), filled)),
    "binning": ridge(side(tuple(p[:, 2:] for p in filled), quantile_bins(["age", "income"]))),
    "outliers": ridge(capped(["income", "visits"])),
    "one_hot": ridge(side(filled, hot())),
    "encode_ordinal": ridge(side(filled, then(SimpleImputer(strategy="constant", fill_value=-1), both(OrdinalEncoder(categories=order, handle_unknown="use_encoded_value", unknown_value=np.nan), CAT)))),
    "rare_group": ridge(side(filled, rare())),
    "target_encode": ridge(side(filled, tuple(TargetEncoder(target_type="continuous").fit(T[["city"]].fillna("?"), y).transform(t[["city"]].fillna("?")) for t in (T, N))), "target_encode"),
    "group_stats": ridge(side(filled, grouped_income())),
    "correlation_filter": ridge(correlated()),
}
print(json.dumps(dict(models=models, preparations=preparations, prepared=flat(Xn))))
