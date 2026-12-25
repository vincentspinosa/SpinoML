from sklearn.feature_selection import f_regression, SelectFdr
X = df.loc[tr, ['b','c','d']]; yy = df.loc[tr, 'y']
F, p = f_regression(X, yy)
k = SelectFdr(f_regression, alpha=0.05).fit(X, yy).get_support()
out({'F': F, 'p': p, 'k': k.astype(float)})
