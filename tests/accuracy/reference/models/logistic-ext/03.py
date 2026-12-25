o = {}
kw = dict(solver="saga", tol=1e-12, max_iter=200000)
o["l1b"] = flat(LR(penalty="l1", C=0.2, **kw).fit(X, yb))
o["enm"] = flat(LR(penalty="elasticnet", l1_ratio=0.6, C=0.3, **kw).fit(X, ym))
o["l1w"] = flat(LR(penalty="l1", C=0.2, **kw).fit(X, yb, sample_weight=w))
print(json.dumps(o))
