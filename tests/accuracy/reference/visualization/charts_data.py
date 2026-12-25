"""Data charts (Proving scientific accuracy §3.7): the data behind each chart recomputed from the columns.
Each case: {"cols": {name: values (null = missing)}, "req": {"columns", "groupBy"}, "options", "extra"}.
References: numpy.histogram (Freedman–Diaconis bin count), matplotlib.cbook.boxplot_stats, pandas
(isna, value_counts, crosstab, corr with pairwise-complete rows), scipy.stats (norm.ppf, gaussian_kde,
t), numpy.histogram2d, statsmodels lowess, scipy.cluster.hierarchy.linkage, sklearn NearestNeighbors.
Numbers are returned with ±∞ / NaN as strings; missing (None) as NaN."""
import json, math, sys
import numpy as np
import pandas as pd
from scipy import stats

NAN = float("nan")


def fl(v):
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else ("inf" if v == math.inf else "-inf" if v == -math.inf else v)


def out(vals):
    return [fl(v) for v in vals]


def num(vals):
    """Finite numbers of a column (missing and non-finite dropped)."""
    return np.array([float(v) for v in vals if v is not None and not isinstance(v, str) and math.isfinite(float(v))])


def fnum(v):
    return None if v is None or isinstance(v, str) or not math.isfinite(float(v)) else float(v)


def q7(x, p):
    return float(np.percentile(x, p * 100, method="linear"))


def bandwidth(x, rule):
    """Scott 1.06·σ·n^(−1/5); Silverman 0.9·min(σ, IQR/1.34)·n^(−1/5) (σ when the IQR is 0). SpinoML's
    conventions (documented): fewer than 2 values or no spread → bandwidth 1."""
    n = len(x)
    if n < 2:
        return 1.0
    s = np.std(x, ddof=1)
    if rule == "scott":
        h = 1.06 * s * n ** -0.2
    else:
        iqr = q7(x, 0.75) - q7(x, 0.25)
        h = 0.9 * (iqr / 1.34 if 0 < iqr / 1.34 < s else s) * n ** -0.2
    return h if h > 0 and math.isfinite(h) else 1.0


def kde(x, grid, h):
    # gaussian_kde scales its kernel by the data's standard deviation: bw_method = h / σ gives bandwidth h.
    # It refuses one value or no spread: there, the same Gaussian sum written out.
    x = np.asarray(x)
    if len(x) >= 2 and np.std(x, ddof=1) > 0:
        return stats.gaussian_kde(x, bw_method=h / np.std(x, ddof=1))(grid)
    g = np.asarray(grid)
    return np.exp(-0.5 * ((g[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * math.sqrt(2 * math.pi))


def box(x):
    from matplotlib import cbook
    s = cbook.boxplot_stats(x, whis=1.5)[0]
    return [s["q1"], s["med"], s["q3"], s["whislo"], s["whishi"]], sorted(s["fliers"].tolist())


def labels_of(keys):
    u = list(dict.fromkeys(k for k in keys if k is not None))
    try:
        if all(math.isfinite(float(k)) for k in u):
            return sorted(u, key=float)
    except ValueError:
        pass
    return sorted(u)


def histogram(c):
    x = num(c["cols"][c["req"]["columns"][0]])
    k = c["options"].get("binCount")
    if k is not None:
        k = min(100, max(1, int(math.floor(k))))
    else:
        k = len(np.histogram_bin_edges(x, bins="fd")) - 1
        k = min(100, max(1, k))
    h, e = np.histogram(x, bins=k)
    return out(list(e) + list(h))


def boxplot(c):
    x = num(c["cols"][c["req"]["columns"][0]])
    b, f = box(x)
    return out(b + [len(x)] + f)


def missing_bars(c):
    df = pd.DataFrame(c["cols"])
    return out(df.isna().sum().tolist())


def scatter(c):
    a, b = c["req"]["columns"]
    xs, ys, idx = [], [], []
    for i, (x, y) in enumerate(zip(c["cols"][a], c["cols"][b])):
        if fnum(x) is not None and fnum(y) is not None:
            xs.append(x), ys.append(y), idx.append(i)
    return out(xs + ys + idx)


def categorical_bars(c):
    v = [k for k in c["extra"]["catKeys"] if k is not None]
    vc = pd.Series(v).value_counts()
    items = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))
    top = c["options"].get("topN", 20)
    cats = [k for k, _ in items[:top]]
    counts = [n for _, n in items[:top]]
    other = sum(n for _, n in items[top:])
    if other:
        cats.append("Other"), counts.append(other)
    return out(counts + [other, 1 if cats == c["extra"]["categories"] else 0])


def ecdf(c):
    x = np.sort(num(c["cols"][c["req"]["columns"][0]]))
    return out(list(x) + list(np.arange(1, len(x) + 1) / len(x)))


def qq_normal(c):
    x = np.sort(num(c["cols"][c["req"]["columns"][0]]))
    n = len(x)
    i = np.arange(1, n + 1)
    p = (i - 0.5) / n if c["options"].get("plottingPosition", "hazen") == "hazen" else (i - 0.375) / (n + 0.25)
    t = stats.norm.ppf(p)
    q1, q3 = q7(x, 0.25), q7(x, 0.75)
    z1, z3 = stats.norm.ppf(0.25), stats.norm.ppf(0.75)
    if q3 == q1:  # no spread between the quartiles: no reference line
        return out(list(t) + list(x) + [NAN, NAN])
    slope = (q3 - q1) / (z3 - z1)
    return out(list(t) + list(x) + [slope, q1 - slope * z1])


def groups_first_seen(c):
    col = c["cols"][c["req"]["columns"][0]]
    g = c["req"].get("groupBy")
    groups = {}
    for i, v in enumerate(col):
        key = c["extra"]["groupKeys"][i] if g else c["req"]["columns"][0]
        if fnum(v) is None or key is None:
            continue
        groups.setdefault(key, []).append(float(v))
    labs = list(groups)[:12]
    return labs, [np.array(groups[k]) for k in labs]


def violin(c, grid_default=64):
    labs, vs = groups_first_seen(c)
    o = c["options"]
    rule = o.get("bandwidthRule", "scott")
    allv = np.concatenate(vs)
    hs = [bandwidth(allv, rule)] * len(vs) if o.get("bandwidthMode", "per_group") == "common" else [bandwidth(v, rule) for v in vs]
    pad = 3 * max(hs)
    g = o.get("gridSize", grid_default)
    lo, hi = allv.min() - pad, allv.max() + pad
    grid = [lo + (hi - lo) * i / (g - 1 or 1) for i in range(g)]
    dens = [x for v, h in zip(vs, hs) for x in kde(v, grid, h)]
    qs = [q7(v, p) for v in vs for p in (0.25, 0.5, 0.75)]
    return out(grid + dens + hs + qs + [1 if labs == c["extra"]["groupLabels"] else 0])


def cube_round(q, r):
    """Nearest hexagon in axial coordinates by cube rounding (Red Blob Games, "Hexagonal grids")."""
    s = -q - r
    half_up = lambda v: math.floor(v + 0.5)  # a point exactly on a shared edge: halves rounded up (either cell is nearest)
    rq, rr, rs = half_up(q), half_up(r), half_up(s)
    dq, dr, ds = abs(rq - q), abs(rr - r), abs(rs - s)
    if dq > dr and dq > ds:
        rq = -rr - rs
    elif dr > ds:
        rr = -rq - rs
    return rq, rr


def hexbin(c):
    """Counts per hexagon of a pointy-top lattice on the axes normalised to [0, 1]: each point goes to its cube-rounded
    hexagon, checked to be a nearest lattice centre (within 1e-12, exact ties on a shared edge either way); the
    centres mapped back to data units. matplotlib.hexbin uses another lattice (gridsize hexagons along x)."""
    a, b = c["req"]["columns"]
    pts = [(float(x), float(y)) for x, y in zip(c["cols"][a], c["cols"][b]) if fnum(x) is not None and fnum(y) is not None]
    P = np.array(pts)
    xmin, ymin = P.min(axis=0)
    dx = (P[:, 0].max() - xmin) or 1.0
    dy = (P[:, 1].max() - ymin) or 1.0
    S3 = math.sqrt(3)
    size = 1 / (c["options"].get("gridSize", 20) * S3)
    centre = lambda q, r: (size * (S3 * q + S3 / 2 * r), size * 1.5 * r)
    counts, nearest = {}, 1
    for x, y in P:
        px, py = (x - xmin) / dx, (y - ymin) / dy
        q, r = cube_round(((S3 / 3) * px - (1 / 3) * py) / size, ((2 / 3) * py) / size)  # pixel → axial (pointy top)
        cx, cy = centre(q, r)
        d0 = (cx - px) ** 2 + (cy - py) ** 2
        for dq, dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
            ox, oy = centre(q + dq, r + dr)
            if (ox - px) ** 2 + (oy - py) ** 2 < d0 - 1e-12 * size * size:
                nearest = 0
        counts[(q, r)] = counts.get((q, r), 0) + 1
    cells = sorted((xmin + centre(q, r)[0] * dx, ymin + centre(q, r)[1] * dy, n) for (q, r), n in counts.items())
    return out([v for t in cells for v in t] + [nearest])


def canon(merges):
    m = sorted(merges, key=lambda t: (round(t[0], 9), t[1], t[2]))
    return [v for t in m for v in t]


def dendrogram(c):
    from scipy.cluster.hierarchy import linkage
    X = np.array(c["extra"]["X"])
    n = len(X)
    Z = linkage(X, method=c["options"].get("linkage", "ward"))
    pos = {leaf: i for i, leaf in enumerate(c["extra"]["leafOrder"])}
    members = {i: [i] for i in range(n)}
    height = {i: 0.0 for i in range(n)}
    merges, contiguous = [], 1
    for k, (a, b, h, _) in enumerate(Z):
        a, b = int(a), int(b)
        xa = np.mean([pos[l] for l in members[a]])
        xb = np.mean([pos[l] for l in members[b]])
        (x1, h1), (x2, h2) = sorted([(xa, height[a]), (xb, height[b])])
        merges.append((h, x1, x2, h1, h2))
        members[n + k] = members[a] + members[b]
        height[n + k] = h
        ps = sorted(pos[l] for l in members[n + k])
        if ps[-1] - ps[0] != len(ps) - 1:
            contiguous = 0
    return out(canon(merges) + [contiguous])


def correlation_heatmap(c):
    names = c["extra"]["columnNames"]  # the chart's own order (dataset order; columns without values dropped)
    df = pd.DataFrame({k: [fnum(v) for v in c["cols"][k]] for k in names}, dtype=float)
    method = c["options"].get("method", "pearson")
    m = df.corr(method=method, min_periods=1)
    if method == "pearson":  # pandas loses nearly constant columns to cancellation: Pearson in exact rationals
        from fractions import Fraction as Fr
        for a in names:
            for b in names:
                ok = df[a].notna() & df[b].notna()
                xa = [Fr(v) for v in df[a][ok]]
                xb = [Fr(v) for v in df[b][ok]]
                if len(xa) < 2:
                    continue
                ma, mb = sum(xa) / len(xa), sum(xb) / len(xb)
                sab = sum((p - ma) * (q - mb) for p, q in zip(xa, xb))
                saa, sbb = sum((p - ma) ** 2 for p in xa), sum((q - mb) ** 2 for q in xb)
                m.loc[a, b] = NAN if saa == 0 or sbb == 0 else (float(sab) / math.sqrt(float(saa) * float(sbb)) if a != b else 1.0)
    cnt = [[int((df[a].notna() & df[b].notna()).sum()) for b in names] for a in names]
    vals = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            v = m.loc[a, b]
            vals.append(NAN if cnt[i][j] < 2 else v)
    return out(vals + [v for r in cnt for v in r])


def strip(c):
    col = c["cols"][c["req"]["columns"][0]]
    keys = c["extra"]["groupKeys"] if c["req"].get("groupBy") else [c["req"]["columns"][0]] * len(col)
    labs = labels_of(keys)
    gi = {k: i for i, k in enumerate(labs)}
    rows = [i for i, v in enumerate(col) if fnum(v) is not None and keys[i] is not None]
    w = c["options"].get("width", 0.35)
    if c["options"].get("layout", "jitter") == "jitter":
        u = iter(c["extra"]["draws"])
        return out([v for i in rows for v in (gi[keys[i]] + (next(u) * 2 - 1) * w, float(col[i]), i)])
    # Swarm: every value once, in its group's band (|offset| ≤ width).
    pts = c["extra"]["points"]
    ok = sorted((int(round(p[0])), p[1], p[2]) for p in pts) == sorted((gi[keys[i]], float(col[i]), i) for i in rows) and all(abs(p[0] - round(p[0])) <= w + 1e-12 for p in pts)
    return out([1 if ok else 0])


def line(c):
    names = c["req"]["columns"]
    xc = c["options"].get("xColumn") or ""
    n = len(c["cols"][names[0]])
    if xc:
        rows = [i for i in range(n) if fnum(c["cols"][xc][i]) is not None]
        rows = sorted(rows, key=lambda i: fnum(c["cols"][xc][i]))  # stable
        x = [fnum(c["cols"][xc][i]) for i in rows]
    else:
        rows = list(range(n))
        x = [i + 1 for i in rows]
    ys = [fnum(c["cols"][k][i]) for k in names for i in rows]
    return out(x + ys + rows)


def grouped_stats(c, f):
    col = c["cols"][c["req"]["columns"][0]]
    keys = c["extra"]["groupKeys"] if c["req"].get("groupBy") else [c["req"]["columns"][0]] * len(col)
    labs = labels_of(keys)[:50]
    res = []
    for lab in labs:
        v = np.array([float(col[i]) for i in range(len(col)) if keys[i] == lab and fnum(col[i]) is not None])
        res += f(v)
    return res + [1 if labs == c["extra"]["groups"] else 0]


def box_grouped(c):
    def f(v):
        if not len(v):
            return [NAN] * 6
        b, fl_ = box(v)
        return b + [len(v)] + fl_
    return out(grouped_stats(c, f))


def mean_ci(c):
    level = c["options"].get("level", 0.95)

    def f(v):
        if len(v) < 2:
            return [NAN] * 4
        m, se = v.mean(), stats.sem(v)
        lo, hi = stats.t.interval(level, len(v) - 1, loc=m, scale=se) if se > 0 else (m, m)
        return [m, lo, hi, len(v)]
    return out(grouped_stats(c, f))


def scatter_trend(c):
    a, b = c["req"]["columns"]
    o = c["options"]
    cb, sb = o.get("colorBy") or "", o.get("sizeBy") or ""
    rows = [i for i in range(len(c["cols"][a])) if fnum(c["cols"][a][i]) is not None and fnum(c["cols"][b][i]) is not None and (not cb or c["cols"][cb][i] is not None) and (not sb or fnum(c["cols"][sb][i]) is not None)]
    x = np.array([float(c["cols"][a][i]) for i in rows])
    y = np.array([float(c["cols"][b][i]) for i in rows])
    res = list(x) + list(y) + rows
    if cb:
        if c["extra"]["colorNumeric"]:
            res += [float(c["cols"][cb][i]) for i in rows]
        else:
            keys = [c["extra"]["colorKeys"][i] for i in rows]
            labs = labels_of(keys)
            res += [labs.index(k) for k in keys]
    if sb:
        res += [float(c["cols"][sb][i]) for i in rows]
    t = o.get("trend", "none")
    if t == "ols":
        slope, icpt = np.polyfit(x, y, 1)
        res += [x.min(), x.max(), icpt + slope * x.min(), icpt + slope * x.max(), slope, icpt]
    elif t == "lowess":
        from statsmodels.nonparametric.smoothers_lowess import lowess
        L = lowess(y, x, frac=o.get("lowessFrac", 2 / 3), it=3, delta=0.0)
        res += list(L[:, 0]) + list(L[:, 1])
    return out(res)


def hist2d(c):
    a, b = c["req"]["columns"]
    P = [(float(x), float(y)) for x, y in zip(c["cols"][a], c["cols"][b]) if fnum(x) is not None and fnum(y) is not None]
    x = np.array([p[0] for p in P])
    y = np.array([p[1] for p in P])
    x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    bins = c["options"].get("bins", 30)
    if c["options"].get("mode", "histogram") == "histogram":
        H, _, _ = np.histogram2d(x, y, bins=[bins, bins], range=[[x0, x1], [y0, y1]])
        cen = lambda lo, hi: np.linspace(lo + (hi - lo) / (2 * bins), hi - (hi - lo) / (2 * bins), bins)
        return out(list(cen(x0, x1)) + list(cen(y0, y1)) + list(H.T.ravel()))
    hx, hy = bandwidth(x, "scott"), bandwidth(y, "scott")
    gx = np.linspace(x0 - 2 * hx, x1 + 2 * hx, bins)
    gy = np.linspace(y0 - 2 * hy, y1 + 2 * hy, bins)
    Z = [np.exp(-0.5 * (((gxx - x) / hx) ** 2 + ((gyy - y) / hy) ** 2)).sum() / (2 * math.pi * hx * hy * len(x)) for gyy in gy for gxx in gx]
    return out(list(gx) + list(gy) + Z)


def cross(c):
    a, b = c["extra"]["keysA"], c["extra"]["keysB"]
    ok = [i for i in range(len(a)) if a[i] is not None and b[i] is not None]
    rows = labels_of([a[i] for i in ok])[:60]
    cols = labels_of([b[i] for i in ok])[:30]
    ct = pd.crosstab(pd.Categorical([a[i] for i in ok], categories=rows), pd.Categorical([b[i] for i in ok], categories=cols), dropna=False)
    return out(ct.to_numpy().ravel().tolist() + [1 if rows == c["extra"]["rows"] and cols == c["extra"]["cols"] else 0])


def complete_rows(c, names, g=None):
    n = len(c["cols"][names[0]])
    return [i for i in range(n) if all(fnum(c["cols"][k][i]) is not None for k in names) and (g is None or c["extra"]["groupKeys"][i] is not None)]


def parallel(c):
    names = c["req"]["columns"]
    g = c["req"].get("groupBy")
    rows = complete_rows(c, names, g)
    res = [float(c["cols"][k][i]) for i in rows for k in names] + rows
    if g:
        keys = [c["extra"]["groupKeys"][i] for i in rows]
        labs = labels_of(keys)
        res += [labs.index(k) for k in keys]
    return out(res)


def pair_plot(c):
    names = c["req"]["columns"]
    g = c["req"].get("groupBy")
    rows = complete_rows(c, names, g)
    vals = [np.array([float(c["cols"][k][i]) for i in rows]) for k in names]
    res = [v for a in vals for v in a] + rows
    codes = None
    if g:
        keys = [c["extra"]["groupKeys"][i] for i in rows]
        labs = labels_of(keys)[:10]
        codes = [labs.index(k) if k in labs else -1 for k in keys]
        res += codes
    for v in vals:
        gv = [v[np.array(codes) == k] for k in range(max(codes) + 1)] if g else [v]
        hs = [bandwidth(x, "scott") if len(x) >= 2 else 1.0 for x in gv]
        pad = 2 * max(hs)
        grid = np.linspace(v.min() - pad, v.max() + pad, 64)
        res += list(grid)
        for x, h in zip(gv, hs):
            res += list(kde(x, grid, h)) if len(x) >= 2 else ([0.0] * 64 if not len(x) else list(np.exp(-0.5 * ((grid - x[0]) / h) ** 2) / (h * math.sqrt(2 * math.pi))))
    return out(res)


def missing_matrix(c):
    names = c["req"]["columns"] or list(c["cols"])
    n = len(c["cols"][names[0]])
    m = min(n, c["options"].get("maxRows", 400))
    rows = list(range(m)) if m == n else [(k * (n - 1)) // max(1, m - 1) for k in range(m)]
    return out(rows + [1 if c["cols"][k][i] is None else 0 for i in rows for k in names])


def k_distance(c):
    from sklearn.neighbors import NearestNeighbors
    names = c["req"]["columns"]
    rows = complete_rows(c, names)
    X = np.array([[float(c["cols"][k][i]) for k in names] for i in rows])
    k = c["options"].get("k", 4)
    # Distances from the differences (scikit-learn's brute force expands ‖a‖² + ‖b‖² − 2a·b, 1e-12 off).
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return out(sorted(np.sort(D, axis=1)[:, k]))


FN = {"histogram": histogram, "boxplot": boxplot, "missing_bars": missing_bars, "scatter": scatter, "categorical_bars": categorical_bars,
      "ecdf": ecdf, "qq_normal": qq_normal, "violin": violin, "kde": lambda c: violin(c, 128), "hexbin": hexbin, "dendrogram": dendrogram,
      "correlation_heatmap": correlation_heatmap, "strip": strip, "line": line, "box_grouped": box_grouped, "mean_ci": mean_ci,
      "scatter_trend": scatter_trend, "hist2d": hist2d, "grouped_bars": cross, "contingency_heatmap": cross, "parallel": parallel,
      "pair_plot": pair_plot, "missing_matrix": missing_matrix, "k_distance": k_distance}
if __name__ == "__main__":
    d = json.load(sys.stdin)
    print(json.dumps({"results": [FN[d["item"]](c) for c in d["cases"]]}))
