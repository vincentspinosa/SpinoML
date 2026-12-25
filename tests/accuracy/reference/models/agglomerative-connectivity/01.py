
import json, sys, warnings
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
warnings.filterwarnings("ignore")
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
n = X.shape[0]
conn = None
if p.get("connectivity_matrix") is not None:
  conn = np.asarray(p["connectivity_matrix"], dtype=np.float64).reshape(n, n)
elif p.get("n_neighbors") is not None:
  conn = kneighbors_graph(X, n_neighbors=int(p["n_neighbors"]), include_self=False, mode="connectivity")
kw = dict(n_clusters=p["n_clusters"], linkage=p["linkage"], connectivity=conn)
g = AgglomerativeClustering(**kw)
g.fit(X)
print(json.dumps({"labels": g.labels_.tolist(), "connectivity": []}))
