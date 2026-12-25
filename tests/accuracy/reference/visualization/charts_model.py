"""Model and refit charts (Proving scientific accuracy §3.7).
Each case sends what the chart is drawn from:
- the run's evaluation rows (row ids, true values, predictions, probabilities, scores — the models
  themselves are verified as algorithms), with the dataset's own target at those rows (alignment check);
- or the training matrix (rows of the final model), for charts the reference recomputes from the data:
  OLS influence and inference (statsmodels), PCA (scikit-learn), silhouettes, the linkage tree (scipy);
- or the run's splits, for refit charts: learning / validation curves (scikit-learn on the same splits),
  the regularization path, partial dependence, boosting stages, the elbow, CV fold scores.
Output: the chart's numbers in the chart's order; flags (1/0) for orders and alignment."""
import json, math, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from charts_data import fl, out, box, NAN, canon  # noqa: E402

TOL_ITER = 1e-12


def lowess(y, x, frac=2 / 3):
    from statsmodels.nonparametric.smoothers_lowess import lowess as lw
    L = lw(y, x, frac=frac, it=3, delta=0.0)
    return list(L[:, 0]) + list(L[:, 1])


def aligned(c):
    """The chart's true values are the dataset's target at its rows (regression: values; classes: labels)."""
    E = c["E"]
    t = c.get("target")
    if t is None:
        return 1
    if c.get("labels"):
        return 1 if all(c["labels"][int(y)] == str(t[r]) for y, r in zip(E["yTrue"], E["rows"])) else 0
    return 1 if all(float(y) == float(t[r]) for y, r in zip(E["yTrue"], E["rows"])) else 0


def reg_points(c, trend):
    E = c["E"]
    y, p = np.array(E["yTrue"]), np.array(E["predictions"])
    r = y - p
    res = list(y) + list(p) + list(r)
    if trend and len(y) >= 3:
        res += lowess(r, p)
    return out(res + [aligned(c)])


def residual_qq(c):
    E = c["E"]
    r = np.sort(np.array(E["yTrue"]) - np.array(E["predictions"]))
    n = len(r)
    t = stats.norm.ppf((np.arange(n) + 0.5) / n)
    q1, q3 = np.percentile(r, 25), np.percentile(r, 75)
    line = [NAN, NAN]
    if q3 > q1:
        s = (q3 - q1) / (stats.norm.ppf(0.75) - stats.norm.ppf(0.25))
        line = [s, q1 - s * stats.norm.ppf(0.25)]
    return out(list(t) + list(r) + line + [aligned(c)])


def residual_hist(c):
    E = c["E"]
    r = np.array(E["yTrue"]) - np.array(E["predictions"])
    h, e = np.histogram(r, bins=c["options"].get("bins", 30))
    return out(list(e) + list(h) + [aligned(c)])


def train_rows(c):
    """The final model's training rows (all rows when the run kept none apart)."""
    X, y = np.array(c["X"], float), np.array(c["y"], float)
    r = c["extra"].get("rows")
    return (X[r], y[r]) if r else (X, y)


def influence(c):
    import statsmodels.api as sm
    X, y = train_rows(c)
    m = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    inf = m.get_influence()
    return m.fittedvalues, inf.resid_studentized_internal, inf.hat_matrix_diag, inf.cooks_distance[0], X.shape[1] + 1


def scale_location(c):
    f, t, h, d, p = influence(c)
    root = np.sqrt(np.abs(t))
    return out(list(f) + list(t) + list(h) + list(d) + list(root) + lowess(root, f) + [p])


def residuals_vs_leverage(c):
    f, t, h, d, p = influence(c)
    hs = [min(h.max() * 1.05, 0.999) * (i + 1) / 40 for i in range(40)]
    cont = [v for lv in (0.5, 1) for hh in hs for v in (hh, math.sqrt(lv * p * (1 - hh) / hh))]
    return out(list(f) + list(t) + list(h) + list(d) + [p] + cont)


def coefficients(c):
    X, y = train_rows(c)
    a, o = c["algo"], c["params"]
    if a == "linear_regression":
        import statsmodels.api as sm
        m = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
        ci = m.conf_int(0.05)
        idx = list(range(len(m.params))) if c["options"].get("includeIntercept") else list(range(1, len(m.params)))
        idx = [i for i in idx if i != 0] + ([0] if c["options"].get("includeIntercept") else [])
        names = (["const"] if c["options"].get("includeIntercept") else []) + c["features"]
        order = ([0] if c["options"].get("includeIntercept") else []) + list(range(1, len(m.params)))
        return out([m.params[i] for i in order] + [ci[i, 0] for i in order] + [ci[i, 1] for i in order]), names
    if a == "ridge":
        from sklearn.linear_model import Ridge
        return out(Ridge(alpha=o.get("alpha", 1.0)).fit(X, y).coef_), c["features"]
    if a == "lasso":
        from sklearn.linear_model import Lasso
        return out(Lasso(alpha=o["alpha"], tol=TOL_ITER, max_iter=1_000_000).fit(X, y).coef_), c["features"]
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=o.get("C", 1.0), tol=TOL_ITER, max_iter=100_000, solver="newton-cg").fit(X, y.astype(int))
    k = c["extra"].get("classIndex", 0)
    return out(m.coef_[0 if m.coef_.shape[0] == 1 else k]), c["features"]


def coefficients_chart(c):
    v, names = coefficients(c)
    return v + [1 if names == c["extra"]["names"] else 0]


def importances(c):
    X, y = np.array(c["X"]), np.array(c["y"])
    if c["options"].get("source") == "model":
        # scikit-learn's definition (weighted impurity decrease per feature, normalised) recomputed on SpinoML's
        # own fitted tree: the tree is verified as an algorithm; scikit-learn breaks tied splits at random.
        from charts_tree import nodes_of
        st = c["extra"]["state"]
        nodes = nodes_of(st["nodes"])
        imp, w = st["impurities"], st["nodeWeights"]
        v = np.zeros(len(c["features"]))
        for i, (f, l, r, _, _) in enumerate(nodes):
            if l >= 0:
                v[f] += w[i] * imp[i] - w[l] * imp[l] - w[r] * imp[r]
        v = v / v.sum() if v.sum() > 0 else v
    elif c["algo"] == "linear_regression":
        from sklearn.linear_model import LinearRegression
        v = np.abs(LinearRegression().fit(*train_rows(c)).coef_)
    else:
        v = np.abs(np.array([x for x in coefficients(c)[0]], float))
    order = sorted(range(len(v)), key=lambda i: (-v[i], i))[: c["options"].get("top", 20)]
    return out([v[i] for i in order] + [1 if [c["features"][i] for i in order] == c["extra"]["names"] else 0])


def confusion(c):
    from sklearn.metrics import confusion_matrix
    E = c["E"]
    k = len(c["labels"])
    m = confusion_matrix(E["yTrue"], E["predictions"], labels=list(range(k)))
    nz = c["options"].get("normalize", "none")
    with np.errstate(invalid="ignore", divide="ignore"):
        s = m if nz == "none" else np.nan_to_num(confusion_matrix(E["yTrue"], E["predictions"], labels=list(range(k)), normalize=nz))
    return out(list(m.ravel()) + list(np.asarray(s, float).ravel()) + [aligned(c)])


def scores_for(c, cls):
    E = c["E"]
    k = len(c["labels"])
    P = E.get("proba")
    if P:
        return np.array(P).reshape(-1, k)[:, cls]
    D = np.array(E["decision"])
    if k == 2:
        return D if cls == 1 else -D
    return D.reshape(-1, k)[:, cls]


def classes_of(c):
    return [1] if len(c["labels"]) == 2 else list(range(len(c["labels"])))


def roc(c):
    from sklearn.metrics import roc_curve, roc_auc_score
    res = []
    for k in classes_of(c):
        y = (np.array(c["E"]["yTrue"]) == k).astype(int)
        s = scores_for(c, k)
        fpr, tpr, thr = roc_curve(y, s)
        res += list(fpr) + list(tpr) + list(thr) + [roc_auc_score(y, s), y.mean()]
    return out(res + [aligned(c)])


def pr_curve(y, s):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    p, r, t = precision_recall_curve(y, s)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(p[:-1] + r[:-1] > 0, 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]), 0.0)
    return p, r, t, f1, average_precision_score(y, s)


def pr(c):
    res = []
    for k in classes_of(c):
        y = (np.array(c["E"]["yTrue"]) == k).astype(int)
        p, r, t, f1, ap = pr_curve(y, scores_for(c, k))
        res += list(p) + list(r) + list(t) + list(f1) + [ap, y.mean()]
    return out(res + [aligned(c)])


def reliability(c):
    nb = c["options"].get("bins", 10)
    strat = c["options"].get("strategy", "uniform")
    res = []
    for k in classes_of(c):
        y = (np.array(c["E"]["yTrue"]) == k).astype(int)
        s = scores_for(c, k)
        edges = np.linspace(0, 1, nb + 1) if strat == "uniform" else np.percentile(s, np.linspace(0, 100, nb + 1))
        ids = np.searchsorted(edges[1:-1], s)  # sklearn calibration_curve's binning
        tot = np.bincount(ids, minlength=nb)
        st = np.bincount(ids, weights=s, minlength=nb)
        tr = np.bincount(ids, weights=y, minlength=nb)
        nz = tot != 0
        res += list(st[nz] / tot[nz]) + list(tr[nz] / tot[nz]) + list(tot[nz]) + list(edges)
    s1 = scores_for(c, classes_of(c)[0])
    H, _, _ = np.histogram2d(s1, np.zeros_like(s1), bins=[20, 1], range=[[0, 1], [-1, 1]])
    return out(res + list(H.T.ravel()) + [aligned(c)])


def proba_hist(c):
    k = len(c["labels"])
    cls = c["extra"]["cls"]
    nb = c["options"].get("bins", 20)
    s = scores_for(c, cls)
    H, _, _ = np.histogram2d(s, np.array(c["E"]["yTrue"], float), bins=[nb, k], range=[[0, 1], [-0.5, k - 0.5]])
    return out(list(H.T.ravel()) + [aligned(c)])


def threshold(c):
    from sklearn.metrics import roc_curve
    y = (np.array(c["E"]["yTrue"]) == 1).astype(int)
    s = scores_for(c, 1)
    p, r, t, f1, ap = pr_curve(y, s)
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    j = tpr - fpr
    ok = np.isfinite(thr)
    best_j = max((j[i], thr[i]) for i in range(len(thr)) if ok[i])  # highest threshold on ties
    best_f = max((f1[i], t[i]) for i in range(len(t)))
    return out(list(p) + list(r) + list(t) + list(f1) + [ap, best_j[1], best_f[1], best_f[0], aligned(c)])


def make_model(c, params=None):
    p = {**c["params"], **(params or {})}
    a = c["algo"]
    from sklearn import linear_model as lm, neighbors as nb, naive_bayes as bayes
    if a == "ridge":
        return lm.Ridge(alpha=p.get("alpha", 1.0))
    if a == "linear_regression":
        return lm.LinearRegression()
    if a == "lasso":
        return lm.Lasso(alpha=p.get("alpha", 1.0), tol=TOL_ITER, max_iter=1_000_000)
    if a == "logistic_regression":
        return lm.LogisticRegression(C=p.get("C", 1.0), tol=TOL_ITER, max_iter=100_000, solver="newton-cg")
    if a == "knn_regressor":
        return nb.KNeighborsRegressor(n_neighbors=p.get("nNeighbors", 5))
    if a == "knn_classifier":
        return nb.KNeighborsClassifier(n_neighbors=p.get("nNeighbors", 5))
    if a == "gaussian_nb":
        return bayes.GaussianNB(var_smoothing=p.get("varSmoothing", 1e-9))
    raise ValueError(a)


SCORERS = {"r2": "r2", "accuracy": "accuracy", "mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error", "rmse": "neg_root_mean_squared_error", "balanced_accuracy": "balanced_accuracy", "f1": "f1"}


def scoring(c):
    """The chart's metric option (default: R² or accuracy), as a scikit-learn scorer name."""
    met = (c.get("options") or {}).get("metric") or ("r2" if c["task"] == "regression" else "accuracy")
    return SCORERS[met]


def score_sign(c):
    """scikit-learn's error scorers are negated; SpinoML's curves show the error itself."""
    return -1 if scoring(c).startswith("neg_") else 1


def meanstd(v):
    """Mean, sample std (0 for one split, SpinoML's convention) and count of the finite scores."""
    v = np.array([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return [NAN, NAN, NAN]
    return [v.mean(), v.std(ddof=1) if len(v) >= 2 else 0.0, len(v)]


def cv_folds(c):
    from sklearn.model_selection import cross_validate
    X, y = np.array(c["X"]), np.array(c["y"])
    cv = [(np.array(s["train"]), np.array(s["test"])) for s in c["splits"]]
    met = c["extra"]["metric"]
    sc = {"r2": "r2", "accuracy": "accuracy", "mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error", "rmse": "neg_root_mean_squared_error", "balanced_accuracy": "balanced_accuracy", "f1": "f1"}[met]
    r = cross_validate(make_model(c), X, y if c["task"] == "regression" else y.astype(int), cv=cv, scoring=sc, return_train_score=True)
    sign = -1 if sc.startswith("neg_") else 1
    te, tr = [sign * v for v in r["test_score"]], [sign * v for v in r["train_score"]]
    res = te + tr
    for v in (te, tr):
        b, f = box(np.array(v))
        res += b + f
    return out(res)


def learning_curve(c):
    from sklearn.model_selection import learning_curve as lc
    X, y = np.array(c["X"]), np.array(c["y"])
    cv = [(np.array(s["train"]), np.array(s["test"])) for s in c["splits"]]
    res = []
    for m in c["extra"]["sizes"]:
        # SpinoML refuses a classification training part with a single class (scikit-learn's GaussianNB / kNN fit it).
        if c["task"] != "regression" and any(len(set(y[np.array(s["train"])[:m]])) < 2 for s in c["splits"]):
            res += [NAN] * 6
            continue
        try:
            _, tr, te = lc(make_model(c), X, y, cv=cv, train_sizes=[m], scoring=scoring(c), shuffle=False, error_score="raise")
            res += meanstd(score_sign(c) * te[0]) + meanstd(score_sign(c) * tr[0])
        except ValueError:
            res += [NAN] * 6
    return out(res)


NAMES = {"alpha": "alpha", "C": "C", "nNeighbors": "n_neighbors", "varSmoothing": "var_smoothing", "fitIntercept": "fit_intercept"}


def validation_curve(c):
    from sklearn.model_selection import validation_curve as vc
    X, y = np.array(c["X"]), np.array(c["y"])
    cv = [(np.array(s["train"]), np.array(s["test"])) for s in c["splits"]]
    name = c["options"]["param"]
    vals = c["extra"]["values"]
    tr, te = vc(make_model(c), X, y, param_name=NAMES[name], param_range=vals, cv=cv, scoring=scoring(c))
    return out([v for i in range(len(vals)) for v in meanstd(score_sign(c) * te[i]) + meanstd(score_sign(c) * tr[i])])


def regularization_path(c):
    X, y = np.array(c["X"]), np.array(c["y"])
    key = {"ridge": "alpha", "lasso": "alpha", "elastic_net": "alpha", "logistic_regression": "C"}[c["algo"]]
    cur = c["params"].get(key, 1.0)
    half = c["options"].get("decades", 5) / 2
    grid = 10 ** np.linspace(math.log10(cur) - half, math.log10(cur) + half, c["options"].get("points", 25))
    coefs = []
    for g in grid:
        m = make_model(c, {key: g}) if c["algo"] != "elastic_net" else __import__("sklearn.linear_model", fromlist=["ElasticNet"]).ElasticNet(alpha=g, l1_ratio=c["params"].get("l1Ratio", 0.5), tol=TOL_ITER, max_iter=1_000_000)
        m.fit(X, y if c["algo"] != "logistic_regression" else y.astype(int))
        coefs.append((m.coef_[0] if m.coef_.shape[0] == 1 else m.coef_[c["extra"].get("classIndex", 0)]) if m.coef_.ndim == 2 else m.coef_)
    C = np.array(coefs)
    return out(list(grid) + list(C.T.ravel()))


def pdp_ice(c):
    from sklearn.inspection import partial_dependence
    X, y = np.array(c["X"]), np.array(c["y"])
    m = make_model(c).fit(X, y if c["task"] == "regression" else y.astype(int))
    j = c["features"].index(c["req"]["columns"][0])
    o = c["options"]
    r = partial_dependence(m, X, [j], kind="both", grid_resolution=o.get("gridResolution", 100), percentiles=(o.get("lowerPercentile", 0.05), o.get("upperPercentile", 0.95)), method="brute", response_method="auto")
    grid = r["grid_values"][0]
    cls = c["extra"].get("classIndex", 0) if c["task"] == "multiclass" else 0
    avg = r["average"][cls]
    ice = r["individual"][cls][: o.get("iceLines", 30)]
    if o.get("centered"):
        avg = avg - avg[0]
        ice = ice - ice[:, :1]
    return out(list(grid) + list(avg) + list(np.ravel(ice)))


def staged_curve(c):
    """The held-out score after each stage, from SpinoML's own fitted trees walked here (raw score = init +
    learning rate × the sum of the leaf values; classes from the sigmoid / softmax). The boosting itself is
    verified as an algorithm (scikit-learn breaks tied splits at random, so its trees can differ on ties)."""
    from charts_tree import nodes_of, walk
    st = c["extra"]["state"]
    X, y = np.array(c["X"], float), np.array(c["y"], float)
    te = np.array(c["splits"][0]["test"])
    nodes = nodes_of(st["nodes"])
    roots = st["treeRoots"]
    lr = st["learningRate"]
    reg = st["kind"] == "gbm_reg"
    K = 1 if reg else (1 if st["nClasses"] == 2 else st["nClasses"])
    init = np.array(st["init"] if isinstance(st["init"], list) else [st["init"]], float)[:K]
    raw = np.tile(init, (len(te), 1))
    vals = []
    for s in range(len(roots) // K):
        for k in range(K):
            raw[:, k] += lr * np.array([nodes[walk(nodes, roots[s * K + k], X[i])][4] for i in te])
        if reg:
            vals.append(float(np.mean((y[te] - raw[:, 0]) ** 2)))
        else:
            pred = (raw[:, 0] > 0).astype(int) if K == 1 else raw.argmax(axis=1)
            vals.append(float(np.mean(pred == y[te])))
    bi = 0
    for i, v in enumerate(vals):
        if (v < vals[bi]) if reg else (v > vals[bi]):
            bi = i
    return out(vals + [bi + 1, vals[bi]])


def elbow(c):
    X = np.array(c["X"])
    kmax = c["options"].get("kMax", 10)
    a, b = [], []
    for k in range(1, kmax + 1):
        if c["algo"] == "kmeans":
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
            m = KMeans(n_clusters=k, n_init=30, random_state=0, tol=1e-12, max_iter=10_000).fit(X)
            a.append(m.inertia_)
            b.append(silhouette_score(X, m.labels_) if k >= 2 else NAN)
        else:
            from sklearn.mixture import GaussianMixture
            m = GaussianMixture(n_components=k, n_init=10, random_state=0, tol=1e-12, max_iter=10_000, reg_covar=c["params"].get("regCovar", 1e-6)).fit(X)
            a.append(m.bic(X)), b.append(m.aic(X))
    return out(a + b)


def scree(c):
    from sklearn.decomposition import PCA
    r = PCA(n_components=c["extra"]["k"]).fit(np.array(c["X"])).explained_variance_ratio_
    return out(list(r) + list(np.cumsum(r)))


def biplot(c):
    from sklearn.decomposition import PCA
    X = np.array(c["X"])
    p = PCA(n_components=c["extra"]["k"]).fit(X)
    S = p.transform(X)[:, :2]
    L = p.components_[:2]
    ln = np.hypot(L[0], L[1])
    order = sorted(range(len(ln)), key=lambda j: (-ln[j], j))[: c["options"].get("maxArrows", 15)]
    reach = np.abs(S).max()
    scale = 0.8 * reach / ln[order[0]] if ln[order[0]] > 0 else 1
    res = list(S.ravel()) + [v for j in order for v in (L[0, j] * scale, L[1, j] * scale)] + list(p.explained_variance_ratio_[:2])
    return out(res + [1 if [c["features"][j] for j in order] == c["extra"]["names"] else 0])


def cluster_scatter(c):
    E = c["E"]
    xs, ys = c["extra"]["x"], c["extra"]["y"]
    labs = sorted(set(E["predictions"]))
    res = []
    for r, l in zip(E["rows"], E["predictions"]):
        if xs[r] is None or ys[r] is None:
            continue
        res += [xs[r], ys[r], labs.index(l)]
    return out(res)


def silhouette(c):
    """sklearn.metrics.silhouette_samples' definition (a: mean distance within the cluster, b: smallest mean
    distance to another cluster, s = (b − a) / max(a, b), 0 for a cluster of one), with distances from the
    differences (scikit-learn's ‖a‖² + ‖b‖² − 2a·b loses ~1e-9)."""
    X, lab = np.array(c["X"], float), np.array(c["extra"]["labels"])
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    ls = sorted(set(lab))
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = lab == lab[i]
        if own.sum() <= 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, lab == l].mean() for l in ls if l != lab[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    res, allv = [], []
    for l in [l for l in ls if l >= 0]:
        v = sorted(s[lab == l], reverse=True)
        res += v
        allv += v
    return out(res + [np.mean(allv), len(allv)])


def anomaly_scores(c):
    h, e = np.histogram(np.array(c["E"]["scores"]), bins=c["options"].get("bins", 40))
    return out(list(e) + list(h) + [-c["extra"]["offset"]])


def model_dendrogram(c):
    from scipy.cluster.hierarchy import linkage
    X = np.array(c["X"])
    n = len(X)
    Z = linkage(X, method=c["params"].get("linkage", "ward"))
    pos = {leaf: i for i, leaf in enumerate(c["extra"]["leafOrder"])}
    members, height = {i: [i] for i in range(n)}, {i: 0.0 for i in range(n)}
    merges = []
    for k, (a, b, h, _) in enumerate(Z):
        a, b = int(a), int(b)
        (x1, h1), (x2, h2) = sorted([(np.mean([pos[l] for l in members[a]]), height[a]), (np.mean([pos[l] for l in members[b]]), height[b])])
        merges.append((h, x1, x2, h1, h2))
        members[n + k] = members[a] + members[b]
        height[n + k] = h
    d = sorted(Z[:, 2], reverse=True)
    k = c["params"].get("nClusters")
    cut = (d[k - 2] + d[k - 1]) / 2 if k and 2 <= k <= n - 1 else NAN
    return out(canon(merges) + [cut])


def loss_curve(c):
    """The training loss per epoch, from a PyTorch run of the same network from SpinoML's initial weights
    (full batch, no shuffling: one step per epoch, the loss taken before the step)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "annex"))
    import mlp_torch
    t = c["extra"]["train"]
    return out(mlp_torch.train({**t, "X": c["X"], "y": c["y"], "returnHistory": True}))


def residual_vs_feature(c):
    from sklearn.linear_model import LinearRegression
    X, y = np.array(c["X"]), np.array(c["y"])
    tr, te = c["extra"]["train"], c["extra"]["test"]
    m = LinearRegression().fit(X[tr], y[tr])
    f = c["features"].index(c["extra"]["feature"])
    return out(list(X[te, f]) + list(y[te] - m.predict(X[te])) + te)


def metric_bars(c):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error as mae, mean_squared_error as mse, r2_score
    X, y = np.array(c["X"]), np.array(c["y"])
    tr, te = c["extra"]["train"], c["extra"]["test"]
    m = LinearRegression().fit(X[tr], y[tr])
    res = []
    for rows in (tr, te):
        p = m.predict(X[rows])
        e = mse(y[rows], p)
        res += [mae(y[rows], p), e, math.sqrt(e), r2_score(y[rows], p)]
    return out(res)


FN = {
    "pred_vs_actual": lambda c: reg_points(c, False), "residuals_vs_fitted": lambda c: reg_points(c, c["options"].get("trend", True)),
    "residual_qq": residual_qq, "residual_hist": residual_hist, "scale_location": scale_location, "residuals_vs_leverage": residuals_vs_leverage,
    "coefficients": coefficients_chart, "importances": importances, "confusion": confusion, "roc": roc, "pr": pr, "reliability": reliability,
    "proba_hist": proba_hist, "threshold": threshold, "cv_folds": cv_folds, "learning_curve": learning_curve, "validation_curve": validation_curve,
    "regularization_path": regularization_path, "pdp_ice": pdp_ice, "staged_curve": staged_curve, "elbow": elbow, "scree": scree,
    "biplot": biplot, "cluster_scatter": cluster_scatter, "silhouette": silhouette, "anomaly_scores": anomaly_scores,
    "model_dendrogram": model_dendrogram, "residual_vs_feature": residual_vs_feature, "metric_bars": metric_bars, "loss_curve": loss_curve,
}
if __name__ == "__main__":
    d = json.load(sys.stdin)
    print(json.dumps({"results": [FN[d["item"]](c) for c in d["cases"]]}))
