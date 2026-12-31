from sklearn.tree import DecisionTreeRegressor as R, DecisionTreeClassifier as C
o = {}
m = R(max_leaf_nodes=7, random_state=0).fit(X, yr); o["r7"] = m.predict(X).tolist(); o["r7n"] = int(m.get_n_leaves())
m = C(max_leaf_nodes=5, random_state=0).fit(X, ym); o["c5"] = m.predict_proba(X).ravel().tolist()
m = R(min_weight_fraction_leaf=0.1, random_state=0).fit(X, yr, sample_weight=w); o["mw"] = m.predict(X).tolist()
m = C(class_weight="balanced", max_depth=3, min_samples_leaf=10, random_state=0).fit(X, ym); o["imp"] = m.feature_importances_.tolist()
m = R(max_depth=4, min_samples_leaf=5, random_state=0).fit(X, yr, sample_weight=w); o["impw"] = m.feature_importances_.tolist()
print(json.dumps(o))
