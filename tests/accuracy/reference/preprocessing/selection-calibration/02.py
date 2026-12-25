from sklearn.model_selection import KFold, StratifiedKFold
out({"k": [list(te) for _, te in KFold(5).split(X)], "s": [list(te) for _, te in StratifiedKFold(5).split(X, ym)]})
