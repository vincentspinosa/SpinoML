from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
tr_ = DecisionTreeRegressor(max_depth=4, random_state=0).fit(X, d["yr"])
rf = RandomForestRegressor(n_estimators=5, bootstrap=False, max_features=None, max_depth=3, random_state=0).fit(X, d["yr"])
lb = (np.array(d["yr"]) > 1.5).astype(int)
lr = LogisticRegression().fit(X, lb)
out({"tc": t.feature_importances_, "tp": t.predict_proba(X).ravel(), "trr": tr_.feature_importances_, "rf": rf.feature_importances_, "or": np.exp(lr.coef_[0])})
