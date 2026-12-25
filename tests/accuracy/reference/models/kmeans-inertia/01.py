"""k-means inertia (sum of squared distances to the closest centre) against scikit-learn's KMeans inertia_
(n_init 10) on well-separated data, where both reach the same partition; also the inertia of SpinoML's own
labels and centres recomputed here. Added after the mutation run: the suites compared the labels only."""
import json, sys
import numpy as np
from sklearn.cluster import KMeans

d = json.loads(sys.stdin.read())
out = []
for c in d["cases"]:
    X = np.array(c["X"])
    m = KMeans(n_clusters=c["k"], n_init=10, random_state=0, tol=1e-12, max_iter=1000).fit(X)
    C = np.array(c["centers"]).reshape(c["k"], -1)
    own = float(((X - C[np.array(c["labels"])]) ** 2).sum())
    out.append([float(m.inertia_), own])
print(json.dumps(out))
