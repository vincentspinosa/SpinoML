from sklearn.decomposition import PCA; X = df[['b','d','y']]; o = PCA(2, svd_solver='full').fit(X[tr]).transform(X)
out({'p1': o[:,0], 'p2': o[:,1]})
