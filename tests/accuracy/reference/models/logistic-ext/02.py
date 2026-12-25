o = {}
o["wb"] = flat(LR(C=0.7, tol=1e-10, max_iter=10000).fit(X, yb, sample_weight=w))
o["wm"] = flat(LR(C=0.7, tol=1e-10, max_iter=10000).fit(X, ym, sample_weight=w))
o["cb"] = flat(LR(C=0.7, class_weight="balanced", tol=1e-10, max_iter=10000).fit(X, ym))
o["nb"] = flat(LR(penalty=None, tol=1e-10, max_iter=10000).fit(X, yb))
print(json.dumps(o))
