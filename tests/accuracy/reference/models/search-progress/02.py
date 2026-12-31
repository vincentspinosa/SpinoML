import json, sys, numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
d = json.loads(sys.stdin.read())
cv = [(np.array(f["train"]), np.array(f["test"])) for f in d["folds"]]
m = GridSearchCV(Ridge(), {"alpha": [0.01, 1, 30, 300], "fit_intercept": [True, False]}, cv=cv).fit(np.array(d["X"]), np.array(d["y"]))
# sklearn grid order (keys sorted): alpha, fit_intercept; ours: alpha, fitIntercept (same order)
print(json.dumps({"mean": m.cv_results_["mean_test_score"].tolist(), "std": (m.cv_results_["std_test_score"] * np.sqrt(5 / 4)).tolist(), "best": int(m.best_index_)}))
