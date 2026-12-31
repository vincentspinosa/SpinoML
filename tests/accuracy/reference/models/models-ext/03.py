from sklearn.ensemble import GradientBoostingRegressor as R, GradientBoostingClassifier as C
o = {"r": R(n_estimators=10, max_depth=3, random_state=0).fit(X, yr).feature_importances_.tolist(),
     "c": C(n_estimators=3, max_depth=2, random_state=0).fit(X, yc).feature_importances_.tolist(),
     "h": R(loss="huber", n_estimators=8, max_depth=2, random_state=0).fit(X, yr).feature_importances_.tolist()}
print(json.dumps(o))
