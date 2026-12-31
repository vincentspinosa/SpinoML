"""Data charts: the data behind each chart recomputed from the columns.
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


def missing_bars(c):
    df = pd.DataFrame(c["cols"])
    return out(df.isna().sum().tolist())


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


def cross(c):
    a, b = c["extra"]["keysA"], c["extra"]["keysB"]
    ok = [i for i in range(len(a)) if a[i] is not None and b[i] is not None]
    rows = labels_of([a[i] for i in ok])[:60]
    cols = labels_of([b[i] for i in ok])[:30]
    ct = pd.crosstab(pd.Categorical([a[i] for i in ok], categories=rows), pd.Categorical([b[i] for i in ok], categories=cols), dropna=False)
    return out(ct.to_numpy().ravel().tolist() + [1 if rows == c["extra"]["rows"] and cols == c["extra"]["cols"] else 0])


FN = {"histogram": histogram, "missing_bars": missing_bars, "categorical_bars": categorical_bars,
      "hexbin": hexbin, 
      "correlation_heatmap": correlation_heatmap, "line": line, "box_grouped": box_grouped, 
      "scatter_trend": scatter_trend, "grouped_bars": cross, 
      }
if __name__ == "__main__":
    d = json.load(sys.stdin)
    print(json.dumps({"results": [FN[d["item"]](c) for c in d["cases"]]}))
