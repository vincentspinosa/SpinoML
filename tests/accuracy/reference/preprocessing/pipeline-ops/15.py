from sklearn.preprocessing import PolynomialFeatures as P; t = P(3, include_bias=False).fit(df[['b','c']]); o = t.transform(df[['b','c']])
out({f't{j}': o[:,j] for j in range(2, o.shape[1])})
