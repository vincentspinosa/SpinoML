from sklearn.metrics import r2_score
m = LinearRegression().fit(X, yr); base = r2_score(yr, m.predict(X)); imp = []
for j, reps in enumerate(d["perms"]):
    row = []
    for pm in reps:
        Xp = X.copy(); Xp[:, j] = X[np.array(pm), j]; row.append(base - r2_score(yr, m.predict(Xp)))
    imp.append(row)
out({"base": base, "imp": imp})
