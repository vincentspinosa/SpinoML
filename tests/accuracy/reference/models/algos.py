"""Reference outputs for the algorithm suites (Proving scientific accuracy §3.3, A1).

stdin:  {"cases": [{"id", "task", "params", "X": rows, "y": labels | values | null, "train": row indexes, "compare": [...]}]}
stdout: {"results": [{"predictions" | "proba" | "decision" | "scores" | "components" | "labels" | "labelProba": [...]} | {"error"}]}

Each SpinoML parameter is mapped to its scikit-learn counterpart below; classes are scikit-learn's classes_
(sorted labels) and class predictions are their indexes; cluster labels are renumbered by first appearance.
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import emit  # noqa: E402


def _gamma(p):
    g = p.get("gamma", "scale")
    return p.get("gammaValue", 0.1) if g == "value" else g


def _tree_kw(p, classify):
    kw = dict(criterion=p.get("criterion", "gini" if classify else "squared_error"), max_depth=p.get("maxDepth"), min_samples_split=p.get("minSamplesSplit", 2), min_samples_leaf=p.get("minSamplesLeaf", 1), min_impurity_decrease=p.get("minImpurityDecrease", 0.0), max_leaf_nodes=p.get("maxLeafNodes"), min_weight_fraction_leaf=p.get("minWeightFractionLeaf", 0.0), ccp_alpha=p.get("ccpAlpha", 0.0), random_state=0)
    mf = p.get("maxFeatures", "all")
    kw["max_features"] = None if mf == "all" else (p.get("maxFeaturesValue") if mf == "number" else mf)
    if classify and p.get("classWeight", "none") != "none":
        kw["class_weight"] = p["classWeight"]
    return kw


class _RidgeLoo:
    """RidgeCV's efficient leave-one-out choice of α, then the SVD solution at that α (RidgeCV's own final
    coefficients come from its GCV eigendecomposition, ~1e-9 less accurate)."""

    def __init__(self, alphas, fit_intercept):
        self.alphas, self.fit_intercept = alphas, fit_intercept

    def fit(self, X, y):
        from sklearn.linear_model import Ridge, RidgeCV

        a = RidgeCV(alphas=self.alphas, fit_intercept=self.fit_intercept).fit(X, y).alpha_
        self.m = Ridge(alpha=a, fit_intercept=self.fit_intercept, solver="svd").fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class ExactMaeTree:
    """CART with the absolute-error criterion, computed exactly: a node's cost Σ|y − median| is the sum of its
    top half minus the sum of its bottom half, taken with math.fsum over the signed values of both children
    together (correctly rounded), so partitions with algebraically equal costs compare equal and the first
    one wins, in scikit-learn's scan order (features in index order, positions left to right, threshold at
    the midpoint). scikit-learn sums the same terms in another order and lets rounding pick among such ties.
    Leaf value: the median (mean of the two middle values for an even count). Stops as scikit-learn: depth,
    min_samples_split, min_samples_leaf, zero impurity, improvement + EPSILON < min_impurity_decrease."""

    EPS = np.finfo(float).eps

    def __init__(self, p):
        self.max_depth = p.get("maxDepth")
        self.mss = p.get("minSamplesSplit", 2)
        self.msl = p.get("minSamplesLeaf", 1)
        self.mid = p.get("minImpurityDecrease", 0.0)

    @staticmethod
    def _signed(vals):
        s = sorted(vals)
        h = len(s) // 2
        return s[len(s) - h :] + [-v for v in s[:h]]

    @staticmethod
    def _median(vals):
        s = sorted(vals)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    def fit(self, X, y, sample_weight=None):
        import math

        self.X, self.y, self.N = np.asarray(X, float), np.asarray(y, float), len(y)
        self.root = self._grow(list(range(self.N)), 0)
        return self

    def _grow(self, idx, depth):
        import math

        yv = [self.y[i] for i in idx]
        node = {"value": self._median(yv)}
        n = len(idx)
        cost_p = math.fsum(self._signed(yv))
        if (self.max_depth is not None and depth >= self.max_depth) or n < self.mss or n < 2 * self.msl or cost_p / n <= self.EPS:
            return node
        best = None
        for f in range(self.X.shape[1]):
            order = sorted(idx, key=lambda i: (self.X[i, f], i))
            ys = [self.y[i] for i in order]
            for pos in range(self.msl, n - self.msl + 1):
                a, b = self.X[order[pos - 1], f], self.X[order[pos], f]
                if a == b:
                    continue
                total = math.fsum(self._signed(ys[:pos]) + self._signed(ys[pos:]))
                if best is None or total < best[0]:
                    best = (total, f, (a + b) / 2, order[:pos], order[pos:])
        if best is None:
            return node
        improvement = math.fsum([cost_p, -best[0]]) / self.N
        if improvement + self.EPS < self.mid:
            return node
        node.update(f=best[1], thr=best[2], left=self._grow(best[3], depth + 1), right=self._grow(best[4], depth + 1))
        return node

    def predict(self, X):
        out = []
        for row in np.asarray(X, float):
            nd = self.root
            while "f" in nd:
                nd = nd["left"] if row[nd["f"]] <= nd["thr"] else nd["right"]
            out.append(nd["value"])
        return np.array(out)

    def get_params(self):
        return {}


class _ExactTree:
    """Regression tree on a gradient (scikit-learn's GradientBoosting trees, criterion friedman_mse), with the
    split chosen exactly: gain (n_L·n_R / n)(mean_L − mean_R)², first maximum in scikit-learn's scan order
    (features by index, positions left to right; threshold at the midpoint). Floats rank the candidates;
    those within 1e-9 of the best are re-decided with fractions (exact ties: the first wins). Duck-types
    scikit-learn's Tree for _update_terminal_regions: apply(X) → leaf ids, value[node, 0, 0]."""

    EPS = np.finfo(float).eps

    def __init__(self, max_depth, mss, msl, mid):
        self.max_depth, self.mss, self.msl, self.mid = max_depth, mss, msl, mid

    def fit(self, X, g):
        self.X, self.g, self.N = X, g, len(g)
        self.nodes, self.value = [], []
        self._grow(list(range(self.N)), 0)
        self.value = np.array(self.value, dtype=float).reshape(-1, 1, 1)
        self.children_left = np.array([-1 if nd is None else nd[2] for nd in self.nodes], dtype=np.intp)
        self.children_right = np.array([-1 if nd is None else nd[3] for nd in self.nodes], dtype=np.intp)
        return self

    def _grow(self, idx, depth):
        from fractions import Fraction as Fr
        import math

        k = len(self.nodes)
        gv = self.g[idx]
        self.nodes.append(None)
        self.value.append(float(np.mean(gv)))
        n = len(idx)
        var = float(np.var(gv))
        if (self.max_depth is not None and depth >= self.max_depth) or n < self.mss or n < 2 * self.msl or var <= self.EPS:
            return k
        cands = []
        tot = math.fsum(gv)
        for f in range(self.X.shape[1]):
            order = sorted(idx, key=lambda i: (self.X[i, f], i))
            ys = self.g[order]
            cs = np.cumsum(ys)
            for pos in range(self.msl, n - self.msl + 1):
                a, b = self.X[order[pos - 1], f], self.X[order[pos], f]
                if a == b:
                    continue
                sl = cs[pos - 1]
                sr = tot - sl
                gain = (pos * (n - pos) / n) * (sl / pos - sr / (n - pos)) ** 2
                cands.append((gain, f, pos, (a + b) / 2, order))
        if not cands:
            return k
        top = max(c[0] for c in cands)
        near = [c for c in cands if c[0] >= top - 1e-9 * max(abs(top), 1e-300)]

        def exact(c):
            gain, f, pos, thr, order = c
            vals = [Fr(float(v)) for v in self.g[order]]
            sl, sr = sum(vals[:pos]), sum(vals[pos:])
            return Fr(pos * (n - pos), n) * (sl / pos - sr / (n - pos)) ** 2

        best, bv = None, None
        for c in near:  # cands are in scan order: keep the first exact maximum
            v = exact(c)
            if bv is None or v > bv:
                best, bv = c, v
        # scikit-learn's FriedmanMSE.impurity_improvement is wL·wR·(meanL − meanR)² / w_node with no division by
        # the number of samples (unlike the other criteria): checked against GradientBoosting* of scikit-learn
        # 1.6.1 with min_impurity_decrease 0.01 (this rule was never reached before: every case had 0).
        cost = float(bv)
        if cost + self.EPS < self.mid:
            return k
        _, f, pos, thr, order = best
        left = self._grow(sorted(order[:pos]), depth + 1)
        right = self._grow(sorted(order[pos:]), depth + 1)
        self.nodes[k] = (f, thr, left, right)
        return k

    def apply(self, X):
        out = np.empty(len(X), dtype=np.intp)
        for r, row in enumerate(np.asarray(X, float)):
            k = 0
            while self.nodes[k] is not None:
                f, thr, l, rgt = self.nodes[k]
                k = l if row[f] <= thr else rgt
            out[r] = k
        return out


class ExactGB:
    """scikit-learn's GradientBoosting (subsample 1, every feature) with the exact trees above; everything
    else is scikit-learn's own code: loss objects, initial raw prediction, Huber δ, leaf line search."""

    def __init__(self, p, classify, n_classes=None):
        self.p, self.classify, self.K = p, classify, n_classes

    def fit(self, X, y, sample_weight=None):
        from sklearn._loss import loss as L
        from sklearn.ensemble._gb import _update_terminal_regions, set_huber_delta

        p = self.p
        X = np.asarray(X, float)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if self.classify:
            self.K = int(max(y)) + 1
            loss = {"log_loss": (L.HalfMultinomialLoss(n_classes=self.K) if self.K > 2 else L.HalfBinomialLoss()), "exponential": L.ExponentialLoss()}[p.get("loss", "log_loss")]
            yy = np.asarray(y, float)
        else:
            lo = p.get("loss", "squared_error")
            loss = {"squared_error": L.HalfSquaredError(), "absolute_error": L.AbsoluteError(), "huber": L.HuberLoss(quantile=p.get("alpha", 0.9)), "quantile": L.PinballLoss(quantile=p.get("alpha", 0.9))}[lo]
            yy = np.asarray(y, float)
        self.loss = loss
        kk = loss.n_classes if loss.is_multiclass else 1
        # scikit-learn's initial estimator (_init_state), fitted without sample weights when none are given,
        # turned into raw predictions by its _init_raw_predictions.
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.ensemble._gb import _init_raw_predictions

        if self.classify:
            init_est = DummyClassifier(strategy="prior")
        elif isinstance(loss, (L.AbsoluteError, L.HuberLoss)):
            init_est = DummyRegressor(strategy="quantile", quantile=0.5)
        elif isinstance(loss, L.PinballLoss):
            init_est = DummyRegressor(strategy="quantile", quantile=p.get("alpha", 0.9))
        else:
            init_est = DummyRegressor(strategy="mean")
        if sample_weight is None:
            init_est.fit(X, yy)
        else:
            init_est.fit(X, yy, sample_weight=sw)
        self.init = _init_raw_predictions(X[:1], init_est, loss, self.classify).reshape(1, -1)
        raw = np.tile(self.init, (len(yy), 1)).astype(float)
        self.stages = []
        mask = np.ones(len(yy), dtype=bool)
        for _ in range(p.get("nEstimators", 100)):
            if isinstance(loss, L.HuberLoss):
                set_huber_delta(loss=loss, y_true=yy, raw_prediction=raw, sample_weight=sw)
            ng = -loss.gradient(y_true=yy, raw_prediction=raw if kk > 1 else raw.ravel(), sample_weight=None)
            ng = ng.reshape(len(yy), -1)
            trees = []
            for k in range(kk):
                yk = np.array(yy == k, dtype=float) if loss.is_multiclass else yy
                t = _ExactTree(p.get("maxDepth", 3), p.get("minSamplesSplit", 2), p.get("minSamplesLeaf", 1), p.get("minImpurityDecrease", 0.0)).fit(X, ng[:, k])
                _update_terminal_regions(loss, t, X, yk, ng[:, k], raw, sw, mask, learning_rate=p.get("learningRate", 0.1), k=k)
                trees.append(t)
            self.stages.append(trees)
        return self

    def _raw(self, X):
        X = np.asarray(X, float)
        raw = np.tile(self.init, (len(X), 1)).astype(float)
        lr = self.p.get("learningRate", 0.1)
        for trees in self.stages:
            for k, t in enumerate(trees):
                raw[:, k] += lr * t.value[:, 0, 0].take(t.apply(X))
        return raw

    def predict_proba(self, X):
        raw = self._raw(X)
        if raw.shape[1] > 1:
            e = np.exp(raw - raw.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        from scipy.special import expit

        z = 2 * raw[:, 0] if self.p.get("loss") == "exponential" else raw[:, 0]
        p1 = expit(z)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        if self.classify:
            return np.argmax(self.predict_proba(X), axis=1)
        return self._raw(X)[:, 0]

    def get_params(self):
        return {}


def _if_features(v):
    """SpinoML's maxFeatures ≤ 1 is a fraction (1 = every feature); scikit-learn reads an int as a count."""
    return float(v) if v <= 1 else int(v)



class ExactLogistic:
    """The exact optimum of scikit-learn's LogisticRegression objective (Proving scientific accuracy §3.2):
    C·Σ wᵢ·loss_i + l1_ratio·‖W‖₁ + (1 − l1_ratio)/2·‖W‖² (intercepts unpenalized; class_weight multiplies
    the loss; binary = one coefficient vector; multinomial = softmax; ovr = one binary model per class, with
    the probabilities normalized as scikit-learn's one-vs-rest).
    Smooth penalties (L2, none) are solved by Newton's method to a gradient of 1e-13 relative; L1 / elastic
    net by L-BFGS-B on the split problem W = U − V (U, V ≥ 0), then Newton on the active set with the signs
    fixed, and a KKT check of the zero coefficients. scikit-learn's own solvers stop on the objective's
    float64 resolution, which on ill-conditioned data leaves the parameters short of the optimum."""

    def __init__(self, p, task):
        self.p = p
        self.task = task

    def _weights(self, y, K):
        if self.p.get("classWeight", "none") == "balanced":
            cnt = np.bincount(y, minlength=K).astype(float)
            cw = len(y) / (K * np.where(cnt > 0, cnt, 1))
            return cw[y]
        return np.ones(len(y))

    def _solve(self, X, Y, sw):
        """Y: n × K one-hot (K = 1: binary 0/1 column). Returns (W (K × d), b (K))."""
        from scipy.optimize import minimize
        p = self.p
        pen = p.get("penalty", "l2")
        C = p.get("C", 1.0)
        l1 = 1.0 if pen == "l1" else p.get("l1Ratio", 0.5) if pen == "elasticnet" else 0.0
        lam2 = 0.0 if pen == "none" else (1 - l1) / C
        lam1 = l1 / C if pen in ("l1", "elasticnet") else 0.0
        fi = p.get("fitIntercept", True)
        n, d = X.shape
        K = Y.shape[1]
        Xa = np.hstack([X, np.ones((n, 1))]) if fi else X
        D = Xa.shape[1]
        pen_mask = np.array([1.0] * d + ([0.0] if fi else []))

        def unpack(th):
            return th.reshape(K, D)

        def f_g_h(th, need_h=True):
            T = unpack(th)
            Z = Xa @ T.T
            if K == 1:
                z = Z[:, 0]
                f = np.sum(sw * (np.logaddexp(0, z) - Y[:, 0] * z))
                pr = 1 / (1 + np.exp(-z))
                g = (Xa.T @ (sw * (pr - Y[:, 0])))[None, :]
                H = (Xa.T * (sw * pr * (1 - pr))) @ Xa if need_h else None
            else:
                Zm = Z - Z.max(axis=1, keepdims=True)
                lse = np.log(np.exp(Zm).sum(axis=1)) + Z.max(axis=1)
                f = np.sum(sw * (lse - np.sum(Y * Z, axis=1)))
                P = np.exp(Z - lse[:, None])
                g = ((P - Y) * sw[:, None]).T @ Xa
                H = None
                if need_h:
                    H = np.zeros((K * D, K * D))
                    for a in range(K):
                        for b_ in range(K):
                            w = sw * P[:, a] * ((a == b_) - P[:, b_])
                            H[a * D:(a + 1) * D, b_ * D:(b_ + 1) * D] = (Xa.T * w) @ Xa
            f = C * f + 0.5 * lam2 * C * np.sum((T * pen_mask) ** 2)
            g = C * g + lam2 * C * T * pen_mask
            if need_h:
                H = C * H + np.diag(np.tile(lam2 * C * pen_mask, K))
            return f, g.ravel(), H

        def newton(th, free):
            for _ in range(200):
                f, g, H = f_g_h(th)
                if lam1 > 0:
                    g = g + lam1 * C * np.sign(th) * np.tile(pen_mask, K)
                gi = g[free]
                Hi = H[np.ix_(free, free)]
                if np.max(np.abs(gi)) <= 1e-13 * max(1.0, abs(f)):
                    break
                step = np.linalg.lstsq(Hi, gi, rcond=None)[0]
                t = 1.0
                while t > 1e-12:
                    cand = th.copy()
                    cand[free] -= t * step
                    if lam1 > 0:
                        pf = free[pen_mask_full[free] > 0]
                        if np.any(np.sign(cand[pf]) != np.sign(th[pf])):
                            t /= 2
                            continue
                    fc = f_g_h(cand, False)[0] + (lam1 * C * np.sum(np.abs(cand) * pen_mask_full) if lam1 > 0 else 0)
                    f0 = f + (lam1 * C * np.sum(np.abs(th) * pen_mask_full) if lam1 > 0 else 0)
                    if fc <= f0 + 1e-15 * abs(f0):
                        break
                    t /= 2
                th = cand
            return th

        pen_mask_full = np.tile(pen_mask, K)
        th0 = np.zeros(K * D)
        if lam1 == 0:
            return unpack(newton(th0, np.arange(K * D)))
        # L1 / elastic net: split W = U − V on the penalized coordinates.
        idx_p = np.where(pen_mask_full > 0)[0]
        idx_u = np.where(pen_mask_full == 0)[0]
        npn = len(idx_p)

        def split_fg(z):
            th = np.zeros(K * D)
            th[idx_p] = z[:npn] - z[npn:2 * npn]
            th[idx_u] = z[2 * npn:]
            f, g, _ = f_g_h(th, False)
            f += lam1 * C * np.sum(z[:2 * npn])
            gz = np.concatenate([g[idx_p] + lam1 * C, -g[idx_p] + lam1 * C, g[idx_u]])
            return f, gz

        bounds = [(0, None)] * (2 * npn) + [(None, None)] * len(idx_u)
        r = minimize(split_fg, np.zeros(2 * npn + len(idx_u)), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 100000, "maxfun": 200000, "ftol": 1e-16, "gtol": 1e-14})
        z = r.x
        th = np.zeros(K * D)
        th[idx_p] = z[:npn] - z[npn:2 * npn]
        th[idx_u] = z[2 * npn:]
        scale = np.max(np.abs(th[idx_p])) if npn else 0
        th[idx_p] = np.where(np.abs(th[idx_p]) <= 1e-10 * max(1, scale), 0.0, th[idx_p])
        free = np.array(sorted(set(idx_u.tolist()) | set(idx_p[th[idx_p] != 0].tolist())), dtype=int)
        th = newton(th, free)
        _, g, _ = f_g_h(th, False)
        zero = idx_p[th[idx_p] == 0]
        if zero.size and np.max(np.abs(g[zero])) > lam1 * C * (1 + 1e-8):
            raise RuntimeError("ExactLogistic: KKT conditions violated at the zero coefficients")
        return unpack(th)

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        yi = np.searchsorted(self.classes_, y)
        sw = self._weights(yi, K) * (np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float))
        fi = self.p.get("fitIntercept", True)
        if K == 2:
            T = self._solve(X, (yi == 1).astype(float)[:, None], sw)
            self.models = [T]
            self.mode = "binary"
        elif self.p.get("multiClass", "multinomial") == "ovr":
            # One binary model per class; class_weight="balanced" is computed on each binary problem.
            self.models = []
            for k in range(K):
                yk = (yi == k).astype(int)
                swk = (self._weights(yk, 2) if self.p.get("classWeight", "none") == "balanced" else np.ones(len(y))) * (np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float))
                self.models.append(self._solve(X, yk.astype(float)[:, None], swk))
            self.mode = "ovr"
        else:
            self.models = [self._solve(X, np.eye(K)[yi], sw)]
            self.mode = "multinomial"
        self.fi = fi
        return self

    def _z(self, X, T):
        X = np.asarray(X, float)
        Xa = np.hstack([X, np.ones((len(X), 1))]) if self.fi else X
        return Xa @ T.T

    def predict_proba(self, X):
        if self.mode == "binary":
            z = self._z(X, self.models[0])[:, 0]
            p1 = 1 / (1 + np.exp(-z))
            return np.column_stack([1 - p1, p1])
        if self.mode == "ovr":
            P = np.column_stack([1 / (1 + np.exp(-self._z(X, T)[:, 0])) for T in self.models])
            return P / P.sum(axis=1, keepdims=True)
        Z = self._z(X, self.models[0])
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build(id_, p, task, n_train):
    from sklearn import cluster, decomposition, ensemble, linear_model, mixture, neighbors, svm, tree
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import KFold, StratifiedKFold

    classify = task in ("binary", "multiclass")
    if id_ == "linear_regression":
        return linear_model.LinearRegression(fit_intercept=p.get("fitIntercept", True))
    if id_ == "ridge":
        if p.get("alphaSelection", "fixed") == "loo":
            return _RidgeLoo(p.get("alphas", [0.1, 1, 10]), p.get("fitIntercept", True))
        return linear_model.Ridge(alpha=p.get("alpha", 1.0), fit_intercept=p.get("fitIntercept", True), solver="svd")
    if id_ == "elastic_net":
        kw = dict(l1_ratio=p.get("l1Ratio", 0.5), fit_intercept=p.get("fitIntercept", True), tol=p.get("tol", 1e-4), max_iter=p.get("maxIter", 1000), positive=p.get("positive", False))
        if p.get("alphaSelection", "fixed") == "cv":
            return linear_model.ElasticNetCV(n_alphas=p.get("nAlphas", 100), eps=p.get("eps", 1e-3), cv=KFold(p.get("cvFolds", 5)), **kw)
        return linear_model.ElasticNet(alpha=p.get("alpha", 1.0), **kw)
    if id_ == "lasso":
        kw = dict(fit_intercept=p.get("fitIntercept", True), tol=p.get("tol", 1e-4), max_iter=p.get("maxIter", 1000), positive=p.get("positive", False))
        if p.get("alphaSelection", "fixed") == "cv":
            return linear_model.LassoCV(n_alphas=p.get("nAlphas", 100), eps=p.get("eps", 1e-3), cv=KFold(p.get("cvFolds", 5)), **kw)
        return linear_model.Lasso(alpha=p.get("alpha", 1.0), **kw)
    if id_ == "logistic_regression":
        return ExactLogistic(p, task)
    if id_ == "gaussian_nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(var_smoothing=p.get("varSmoothing", 1e-9), priors=p.get("priors"))
    if id_ in ("svc", "svr"):
        lib = p.get("solver", "smo") == "liblinear"
        tol = p.get("tol")
        if id_ == "svc":
            if lib:
                return svm.LinearSVC(C=p.get("C", 1.0), loss=p.get("loss", "squared_hinge"), fit_intercept=p.get("fitIntercept", True), tol=tol or 1e-4, max_iter=p.get("maxIter") or 1000, class_weight=None if p.get("classWeight", "none") == "none" else "balanced", random_state=0)
            return svm.SVC(C=p.get("C", 1.0), kernel=p.get("kernel", "rbf"), gamma=_gamma(p), degree=p.get("degree", 3), coef0=p.get("coef0", 0.0), shrinking=p.get("shrinking", True), tol=tol or 1e-3, decision_function_shape=p.get("decisionFunctionShape", "ovr"), class_weight=None if p.get("classWeight", "none") == "none" else "balanced")
        eps = p.get("epsilon")
        if lib:
            return svm.LinearSVR(C=p.get("C", 1.0), epsilon=0.0 if eps is None else eps, fit_intercept=p.get("fitIntercept", True), tol=tol or 1e-4, max_iter=p.get("maxIter") or 1000, random_state=0)
        return svm.SVR(C=p.get("C", 1.0), epsilon=0.1 if eps is None else eps, kernel=p.get("kernel", "rbf"), gamma=_gamma(p), degree=p.get("degree", 3), coef0=p.get("coef0", 0.0), shrinking=p.get("shrinking", True), tol=tol or 1e-3)
    if id_ in ("knn_regressor", "knn_classifier"):
        cls = neighbors.KNeighborsClassifier if classify else neighbors.KNeighborsRegressor
        return cls(n_neighbors=p.get("nNeighbors", 5), weights=p.get("weights", "uniform"), metric=p.get("metric", "minkowski"), p=p.get("p", 2), algorithm="brute")
    if id_ in ("decision_tree_regressor", "random_forest_regressor") and p.get("criterion") == "absolute_error" and not (id_ == "random_forest_regressor" and p.get("bootstrap", True)):
        return ExactMaeTree(p)
    if id_ in ("decision_tree_regressor", "decision_tree_classifier"):
        return (tree.DecisionTreeClassifier if classify else tree.DecisionTreeRegressor)(splitter=p.get("splitter", "best"), **_tree_kw(p, classify))
    if id_ in ("random_forest_regressor", "random_forest_classifier"):
        kw = _tree_kw(p, classify)
        return (ensemble.RandomForestClassifier if classify else ensemble.RandomForestRegressor)(n_estimators=p.get("nEstimators", 100), bootstrap=p.get("bootstrap", True), **kw)
    if id_ in ("gradient_boosting_regressor", "gradient_boosting_classifier") and p.get("subsample", 1) == 1 and p.get("maxFeatures", "all") == "all":
        return ExactGB(p, classify)
    if id_ in ("gradient_boosting_regressor", "gradient_boosting_classifier"):
        mf = p.get("maxFeatures", "all")
        kw = dict(n_estimators=p.get("nEstimators", 100), learning_rate=p.get("learningRate", 0.1), max_depth=p.get("maxDepth", 3), min_samples_split=p.get("minSamplesSplit", 2), min_samples_leaf=p.get("minSamplesLeaf", 1), subsample=p.get("subsample", 1.0), max_features=None if mf == "all" else mf, min_impurity_decrease=p.get("minImpurityDecrease", 0.0), random_state=0)
        if classify:
            return ensemble.GradientBoostingClassifier(loss=p.get("loss", "log_loss"), **kw)
        return ensemble.GradientBoostingRegressor(loss=p.get("loss", "squared_error"), alpha=p.get("alpha", 0.9), **kw)
    if id_ == "kmeans":
        return cluster.KMeans(n_clusters=p.get("nClusters", 8), init=p.get("init", "k-means++"), n_init=p.get("nInit") or 10, max_iter=p.get("maxIter", 300), tol=p.get("tol", 1e-4), random_state=0, algorithm="lloyd")
    if id_ == "dbscan":
        return cluster.DBSCAN(eps=p.get("eps", 0.5), min_samples=p.get("minSamples", 5), metric=p.get("metric", "euclidean"), p=p.get("p", 2))
    if id_ == "agglomerative":
        thr = p.get("distanceThreshold")
        return cluster.AgglomerativeClustering(n_clusters=None if thr is not None else p.get("nClusters", 2), linkage=p.get("linkage", "ward"), metric=p.get("metric", "euclidean"), distance_threshold=thr)
    if id_ == "gaussian_mixture":
        return mixture.GaussianMixture(n_components=p.get("nComponents", 2), covariance_type=p.get("covarianceType", "full"), tol=p.get("tol", 1e-3), reg_covar=p.get("regCovar", 1e-6), max_iter=p.get("maxIter", 100), n_init=max(p.get("nInit", 1), 10), init_params=p.get("initParams", "kmeans"), random_state=0)
    if id_ == "isolation_forest":
        ms = p.get("maxSamples")
        return ensemble.IsolationForest(n_estimators=p.get("nEstimators", 100), max_samples="auto" if ms is None else ms, contamination="auto" if p.get("contamination") is None else p["contamination"], bootstrap=p.get("bootstrap", False), max_features=_if_features(p.get("maxFeatures", 1.0)), random_state=0)
    if id_ == "pca":
        mode = p.get("nComponents", "all")
        nc = {"all": None, "integer": p.get("k", 2), "variance_fraction": p.get("fraction", 0.95), "mle": "mle"}[mode]
        return decomposition.PCA(n_components=nc, whiten=p.get("whiten", False), svd_solver="full")
    if id_ == "calibrated":
        base = build(p.get("baseAlgorithm", "knn_classifier"), json.loads(p.get("baseParams") or "{}"), task, n_train)
        return CalibratedClassifierCV(base, method=p.get("method", "sigmoid"), cv=StratifiedKFold(p.get("cvFolds", 5)), ensemble=p.get("ensemble", True))
    if id_ == "mlp":
        # Convex case only: no hidden layer, full-batch L-BFGS to convergence: ridge regression (mean squared
        # error + l2Penalty·‖W‖²: alpha = n·l2Penalty) or multinomial logistic regression.
        lam = p.get("l2Penalty", 0.0)
        if classify:
            return linear_model.LogisticRegression(C=1.0 / (2 * n_train * lam) if lam > 0 else np.inf, tol=1e-12, max_iter=100000)
        return linear_model.Ridge(alpha=n_train * lam, solver="svd") if lam > 0 else linear_model.LinearRegression()
    raise ValueError(f"no reference for {id_}")


def canonical(labels):
    m = {}
    for v in labels:
        if v >= 0 and v not in m:
            m[v] = len(m)
    return [m[v] if v >= 0 else int(v) for v in labels], m


def run(c, seed=0):
    X = np.array(c["X"], dtype=float)
    tr = np.array(c["train"], dtype=int)
    task, p, id_ = c["task"], c["params"], c["id"]
    classify = task in ("binary", "multiclass")
    y = None
    if c.get("y") is not None:
        yr = np.array(c["y"])
        if classify:
            classes = sorted(set(c["y"]))
            y = np.array([classes.index(v) for v in c["y"]])
        else:
            y = yr.astype(float)
    if id_ == "pca" and p.get("standardize"):
        from sklearn.preprocessing import StandardScaler

        s = StandardScaler().fit(X[tr])
        X = s.transform(X)
    m = build(id_, p, task, len(tr))
    if seed and "random_state" in m.get_params():
        m.set_params(random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if y is not None and c.get("weights") is not None:
            m.fit(X[tr], y[tr], sample_weight=np.array(c["weights"])[tr])
        elif y is not None:
            m.fit(X[tr], y[tr])
        else:
            m.fit(X[tr])
    out = {}
    for k in c["compare"]:
        if k == "predictions":
            thr = (c.get("params") or {}).get("threshold")
            if c.get("task") == "binary" and isinstance(thr, (int, float)) and thr != 0.5 and hasattr(m, "predict_proba"):
                # SpinoML's documented rule: the second class when its probability is at least the threshold.
                out[k] = (m.predict_proba(X)[:, 1] >= thr).astype(float).tolist()
                continue
            out[k] = (m.fit_predict(X[tr]) if not hasattr(m, "predict") else m.predict(X)).astype(float).tolist()
        elif k == "proba":
            out[k] = m.predict_proba(X).ravel().tolist()
        elif k == "decision":
            out[k] = np.asarray(m.decision_function(X)).ravel().tolist()
        elif k == "scores":
            out[k] = (-m.score_samples(X)).tolist()
        elif k == "components":
            out[k] = m.transform(X).ravel().tolist()
        elif k == "labels":
            lab = m.labels_ if hasattr(m, "labels_") and not hasattr(m, "predict") else m.predict(X)
            can, mp = canonical([int(v) for v in lab])
            out["labels"] = [float(v) for v in can]
            if hasattr(m, "predict_proba"):
                P = m.predict_proba(X)
                w = P.shape[1]
                perm = sorted(range(w), key=lambda j: mp.get(j, w + j))
                out["labelProba"] = P[:, perm].ravel().tolist()
    return out


def run_any(c):
    """The first random_state in 0..anySeed−1 whose outputs equal SpinoML's within the tolerance."""
    tol = c.get("tol", 1e-9)
    first = None
    for seed in range(c["anySeed"]):
        out = run(c, seed)
        first = first or out
        ok = all(len(out[k]) == len(v) and all(abs(a - b) <= tol * max(1.0, abs(b)) for a, b in zip(v, out[k])) for k, v in (c.get("spino") or {}).items())
        if ok:
            return out
    return first


def main():
    res = []
    for c in json.load(sys.stdin)["cases"]:
        try:
            res.append(run_any(c) if c.get("anySeed") else run(c))
        except Exception as e:  # reported, never hidden
            res.append({"error": f"{type(e).__name__}: {e}"})
    emit({"results": res})


if __name__ == "__main__":
    main()
