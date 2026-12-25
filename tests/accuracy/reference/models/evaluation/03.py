from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
tr_ = DecisionTreeRegressor(max_depth=4, random_state=0).fit(X, d["yr"])
rf = RandomForestRegressor(n_estimators=5, bootstrap=False, max_features=None, max_depth=3, random_state=0).fit(X, d["yr"])
kn = KNeighborsClassifier(n_neighbors=7).fit(X, y)
lb = (np.array(d["yr"]) > 1.5).astype(int)
lr = LogisticRegression().fit(X, lb)
gm = GaussianMixture(n_components=2, random_state=0).fit(X)
out({"tc": t.feature_importances_, "tp": t.predict_proba(X).ravel(), "trr": tr_.feature_importances_, "rf": rf.feature_importances_, "kp": kn.predict_proba(X).ravel(), "or": np.exp(lr.coef_[0]), "np": gm._n_parameters()})
