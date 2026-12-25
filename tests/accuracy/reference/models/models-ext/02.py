from sklearn.neighbors import KNeighborsClassifier as K, KNeighborsRegressor as R
o = {}
for m in ["manhattan", "chebyshev", "cosine"]:
    o[m + "_p"] = K(n_neighbors=6, metric=m, weights="distance").fit(X, yc).predict_proba(X[:30]).ravel().tolist()
    o[m + "_r"] = R(n_neighbors=6, metric=m).fit(X, yr).predict(X[:30]).tolist()
print(json.dumps(o))
