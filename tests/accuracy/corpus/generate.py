#!/usr/bin/env python3
"""
Reference corpus: fixed, versioned, hashed inputs for every
comparison. Generated ONCE and committed; `--check` regenerates into a temporary folder and
verifies that every file is the committed one (so anyone can confirm the corpus is what this script
produces, on their machine): the same rows, texts and missing values, and the same numbers within
1e-12. Not the same bytes: the last digit of a sum of products depends on the mathematical library
that numpy uses. The hashes of the committed files are checked by corpus.test.ts.

  python3 tests/accuracy/corpus/generate.py           # (re)write the corpus and manifest.json
  python3 tests/accuracy/corpus/generate.py --check   # regenerate elsewhere and compare

Floats are written with repr() (shortest round-trip form), so JavaScript and Python parse the
exact same doubles. Missing values are empty fields. Requires numpy and scikit-learn.
"""
import csv
import hashlib
import json
import math
import os
import sys
import tempfile

import numpy as np
from sklearn import datasets

TOLERANCE = 1e-12
HERE = os.path.dirname(os.path.abspath(__file__))


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f):
            return ""
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return repr(f)
    return str(v)


def write(out, name, header, rows, meta):
    path = os.path.join(out, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return name, {"file": f"{name}.csv", "sha256": digest, "rows": len(rows), "columns": header, **meta}


def table(X, y=None, names=None, target="y"):
    X = np.asarray(X)
    names = names or [f"x{i + 1}" for i in range(X.shape[1])]
    header = list(names) + ([target] if y is not None else [])
    rows = [list(X[i]) + ([y[i]] if y is not None else []) for i in range(X.shape[0])]
    return header, rows


def build(out):
    m = {}

    def add(name, header, rows, **meta):
        k, v = write(out, name, header, rows, meta)
        m[k] = v

    # ── Synthetic, by task ────────────────────────────────────────────
    for size, n, p in (("small", 30, 4), ("medium", 2000, 8)):
        rng = np.random.default_rng(1000 + n)
        X = rng.normal(size=(n, p)) * rng.uniform(0.5, 20, size=p) + rng.uniform(-50, 50, size=p)
        beta = rng.normal(size=p)
        y = X @ beta + rng.normal(scale=2.0, size=n)
        add(f"reg_{size}", *table(X, y), task="regression", target="y", description=f"Linear signal plus Gaussian noise, {n} rows, {p} features of different scales")
        Xc, yc = datasets.make_classification(n_samples=n, n_features=p, n_informative=max(2, p // 2), n_redundant=1, random_state=11 + n)
        add(f"bin_{size}", *table(Xc, yc), task="binary", target="y", description=f"make_classification, 2 classes, {n} rows")
        Xm, ym = datasets.make_classification(n_samples=n, n_features=p, n_informative=max(3, p // 2), n_redundant=0, n_classes=3 if size == "small" else 5, n_clusters_per_class=1, random_state=21 + n)
        add(f"multi_{size}", *table(Xm, ym), task="multiclass", target="y", description=f"make_classification, {3 if size == 'small' else 5} classes, {n} rows")
    Xb, yb = datasets.make_blobs(n_samples=600, centers=4, n_features=3, cluster_std=[0.6, 1.0, 1.5, 0.8], random_state=7)
    add("clusters", *table(Xb, yb, target="cluster"), task="clustering", target="cluster", description="4 Gaussian blobs of different spreads (true labels in 'cluster')")
    rng = np.random.default_rng(31)
    inl = rng.normal(size=(950, 5))
    outl = rng.uniform(-8, 8, size=(50, 5))
    Xa = np.vstack([inl, outl])
    ya = np.array([0] * 950 + [1] * 50)
    perm = rng.permutation(1000)
    add("anomaly", *table(Xa[perm], ya[perm], target="outlier"), task="anomaly", target="outlier", description="950 Gaussian inliers, 50 uniform outliers (label in 'outlier')")

    # ── Edge cases ────────────────────────────────────────────────────
    rng = np.random.default_rng(41)
    n = 40
    base = rng.normal(size=n)
    add("edge_constant", ["const", "near_const", "x", "y"], [[3.5, 1.0 + (1e-13 if i == 0 else 0.0), base[i], 2 * base[i] + 1] for i in range(n)], task="regression", target="y", description="A constant column and a column constant except for 1e-13 on one row")
    add("edge_collinear", ["a", "b", "a_plus_b", "y"], [[base[i], base[(i + 3) % n], base[i] + base[(i + 3) % n], base[i] - base[(i + 3) % n]] for i in range(n)], task="regression", target="y", description="a_plus_b = a + b exactly")
    Xw = rng.normal(size=(10, 20))
    add("edge_n_lt_p", *table(Xw, Xw[:, 0] + rng.normal(scale=0.1, size=10)), task="regression", target="y", description="10 rows, 20 features")
    add("edge_ties", ["x", "score", "y"], [[float(i % 4), [0.1, 0.4, 0.4, 0.8, 0.8, 0.8][i % 6], i % 2] for i in range(36)], task="binary", target="y", description="Many tied values and tied scores")
    rows = [[float(i % 5), float(i % 3), i % 2] for i in range(15)]
    add("edge_duplicates", ["a", "b", "y"], rows + rows[:6], task="binary", target="y", description="Exact duplicate rows")
    add("edge_single_class", ["x1", "x2", "y"], [[float(v), float(v * v), 1] for v in range(20)], task="binary", target="y", description="Only one class present")
    Xi, yi = datasets.make_classification(n_samples=2000, n_features=5, weights=[0.99, 0.01], flip_y=0, random_state=51)
    add("edge_imbalance", *table(Xi, yi), task="binary", target="y", description="1 % positive class")
    rng = np.random.default_rng(61)
    Xm = rng.normal(size=(60, 4))
    Xm[rng.random(size=(60, 4)) < 0.15] = np.nan
    Xm[5, :] = np.nan
    Xm[:, 3] = np.nan
    add("edge_missing", ["a", "b", "c", "all_missing"], Xm.tolist(), task="none", description="15 % missing at random, one row and one column entirely missing")
    add("edge_magnitudes", ["huge", "tiny", "subnormal", "mixed"], [[1e300 * (i + 1), 1e-300 * (i + 1), 5e-324 * (i + 1), (1e200 if i % 2 else -1e-200) * (i + 1)] for i in range(12)], task="none", description="Values near the float64 limits, subnormals and mixed signs")
    add("edge_nonpositive", ["with_zero", "with_negative", "positive"], [[float(i), float(i - 5), float(i + 1) / 3] for i in range(12)], task="none", description="Zeros and negatives for logarithms, Box-Cox and power transforms")
    cats = ["common"] * 40 + ["frequent"] * 25 + ["rare_a", "rare_b", "rare_c"]
    rng = np.random.default_rng(71)
    add("edge_categories", ["cat", "x", "y"], [[c, float(rng.normal()), float(rng.normal() + (2 if c == "common" else 0))] for c in cats], task="regression", target="y", description="Categories with rare levels")
    add("edge_categories_unseen", ["cat", "x", "y"], [[c, 0.5, 1.0] for c in ["common", "frequent", "never_seen", "rare_a"]], task="regression", target="y", description="New rows with a level never seen in edge_categories")
    texts = ["Zürich", "naïve café", "東京", "Ελλάδα", "", "  padded  ", "UPPER lower", "emoji 🎉", "a,b;c", "line\nbreak"]
    add("edge_text", ["text", "n"], [[s, i] for i, s in enumerate(texts)], task="none", description="Unicode, empty, padded, separators and a line break inside quotes")
    dates = ["2020-02-28", "2020-02-29", "2020-03-01", "2021-02-28", "2021-03-01", "1900-02-28", "2000-02-29", "2024-03-31T01:30:00+01:00", "2024-03-31T03:30:00+02:00", "2024-10-27T02:30:00+02:00", "2024-10-27T02:30:00+01:00", "1970-01-01T00:00:00Z"]
    add("edge_dates", ["date", "n"], [[d, i] for i, d in enumerate(dates)], task="none", description="Leap years (2000 yes, 1900 no), DST changes in Europe/Paris, explicit offsets, the epoch")

    # ── Classic datasets (scikit-learn, no download) ──────────────────
    for name, loader, task in (("iris", datasets.load_iris, "multiclass"), ("wine", datasets.load_wine, "multiclass"), ("breast_cancer", datasets.load_breast_cancer, "binary"), ("diabetes", datasets.load_diabetes, "regression"), ("digits", datasets.load_digits, "multiclass")):
        d = loader()
        names = [str(f).replace(" ", "_").replace("(", "").replace(")", "") for f in d.feature_names] if hasattr(d, "feature_names") else None
        add(name, *table(d.data, d.target, names=names, target="target"), task=task, target="target", description=f"sklearn.datasets.load_{name}")
    return m


def largest_difference(name, folder):
    """The largest difference between a committed file and a new one, relative to the size of the numbers of its
    column; infinity when a row, a text or a missing value differs."""
    tables = []
    for d in (HERE, folder):
        with open(os.path.join(d, f"{name}.csv"), encoding="utf-8", newline="") as fh:
            tables.append(list(csv.reader(fh)))
    old, new = tables
    if old[0] != new[0] or len(old) != len(new) or any(len(a) != len(b) for a, b in zip(old, new)):
        return math.inf
    worst = 0.0
    for a, b in zip(zip(*old[1:]), zip(*new[1:])):
        if a == b:
            continue
        try:
            size = float(np.median([abs(float(v)) for v in a if v != ""]))
            for x, y in zip(a, b):
                if x != y:
                    x, y = float(x), float(y)
                    worst = max(worst, abs(x - y) / (max(abs(x), size) or 5e-324))
        except ValueError:  # a text, or a missing value
            return math.inf
    return worst if math.isfinite(worst) else math.inf


def main():
    if "--check" in sys.argv:
        committed = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))["files"]
        with tempfile.TemporaryDirectory() as tmp:
            fresh = build(tmp)
            differences = {k: largest_difference(k, tmp) if k in fresh else math.inf for k in committed}
        bad = {k: repr(d) for k, d in differences.items() if d > TOLERANCE}
        extra = [k for k in fresh if k not in committed]
        print(json.dumps({"files": len(committed), "mismatch": bad, "new": extra, "largest_difference": repr(max(differences.values()))}))
        sys.exit(1 if bad or extra else 0)
    files = build(HERE)
    import sklearn
    manifest = {"format": "spinoml-accuracy-corpus", "version": 1, "generator": "tests/accuracy/corpus/generate.py", "numpy": np.__version__, "scikit-learn": sklearn.__version__, "files": files}
    with open(os.path.join(HERE, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"{len(files)} corpus files written")


if __name__ == "__main__":
    main()
