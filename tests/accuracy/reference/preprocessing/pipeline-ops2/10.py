from sklearn.neighbors import LocalOutlierFactor as L; X = df[['b','d','y']]; m = L(n_neighbors=10, novelty=True).fit(X[tr])
o = -m.score_samples(X); o[tr] = -m.negative_outlier_factor_
out({'s': o})
