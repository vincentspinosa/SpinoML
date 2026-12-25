from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
m = make_pipeline(StandardScaler(), PCA(n_components=3)).fit(X)
print(json.dumps({"z": m.transform(X).ravel().tolist(), "r": m[-1].explained_variance_ratio_.tolist()}))
