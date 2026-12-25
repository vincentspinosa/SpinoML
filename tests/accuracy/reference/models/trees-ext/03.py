from sklearn.tree import DecisionTreeRegressor as R, DecisionTreeClassifier as C
p = R(max_depth=5, random_state=0).cost_complexity_pruning_path(X, yr)
q = C(max_depth=5, random_state=0).cost_complexity_pruning_path(X, ym)
print(json.dumps({"ra": p.ccp_alphas.tolist(), "ri": p.impurities.tolist(), "ca": q.ccp_alphas.tolist(), "ci": q.impurities.tolist()}))
