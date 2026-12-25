from sklearn.linear_model import LogisticRegression
m = LogisticRegression(C=0.5, max_iter=500).fit(X[tr], y[tr])
out({'p': m.predict(X[te]), 'pr': m.predict_proba(X[te])})
