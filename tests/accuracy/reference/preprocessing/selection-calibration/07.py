from sklearn.calibration import CalibratedClassifierCV as CC
res = []
for c in d["cases"]:
    y = yb if c["y"] == "yb" else ym
    m = CC(eval(c["py"]), method=c["method"], cv=5, ensemble=c["ensemble"]).fit(X, y)
    res.append(m.predict_proba(X).ravel().tolist())
out(res)
