from sklearn.cluster import AgglomerativeClustering as A
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist
o = {}
for link, met in [("average", "manhattan"), ("complete", "cosine"), ("single", "euclidean")]:
    o[link + met] = A(n_clusters=4, linkage=link, metric=met).fit(X).labels_.tolist()
    o["c_" + link + met] = float(cophenet(linkage(X, method=link, metric={"manhattan": "cityblock"}.get(met, met)), pdist(X, {"manhattan": "cityblock"}.get(met, met)))[0])
o["c_ward"] = float(cophenet(linkage(X, method="ward"), pdist(X))[0])
print(json.dumps(o))
