from sklearn.preprocessing import PolynomialFeatures as P; t = P(3, interaction_only=True, include_bias=False).fit(df[['b','c','d']]); o = t.transform(df[['b','c','d']])
out({f't{j}': o[:,j] for j in range(3, o.shape[1])})
