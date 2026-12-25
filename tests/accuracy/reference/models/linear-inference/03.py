from sklearn.linear_model import RidgeCV
m = RidgeCV(alphas=d["alphas"], store_cv_results=True).fit(X, y)
Xc = X - X.mean(0); s = np.linalg.svd(Xc, compute_uv=False)
out({"a": m.alpha_, "loo": m.cv_results_.mean(0), "df": [1 + float(np.sum(s**2 / (s**2 + a))) for a in d["alphas"]]})
