from sklearn.ensemble import GradientBoostingRegressor as R, GradientBoostingClassifier as C
o = {}
o["rw"] = R(n_estimators=15, max_depth=2, random_state=0).fit(X, yr, sample_weight=w).predict(X).tolist()
o["bw"] = C(n_estimators=15, max_depth=2, random_state=0).fit(X, yb, sample_weight=w).predict_proba(X).ravel().tolist()
o["mw"] = C(n_estimators=8, max_depth=2, random_state=0).fit(X, ym, sample_weight=w).predict_proba(X).ravel().tolist()
o["mid"] = R(n_estimators=15, max_depth=3, min_impurity_decrease=0.05, random_state=0).fit(X, yr).predict(X).tolist()
o["exp"] = C(loss="exponential", n_estimators=15, max_depth=2, random_state=0).fit(X, yb, sample_weight=w).predict_proba(X).ravel().tolist()
print(json.dumps(o))
