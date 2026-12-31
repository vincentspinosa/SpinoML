from sklearn.linear_model import enet_path, ElasticNetCV
Xc = X - X.mean(0); yc = y - y.mean()
al, coefs, _ = enet_path(Xc, yc, l1_ratio=d["l1"], n_alphas=20, tol=1e-10, max_iter=100000)
m = ElasticNetCV(l1_ratio=d["l1"], n_alphas=30, tol=1e-10, max_iter=100000).fit(X, y)
out({"al": al, "coefs": coefs.T, "a": m.alpha_, "grid": m.alphas_, "mse": m.mse_path_.mean(1), "coef": m.coef_})
