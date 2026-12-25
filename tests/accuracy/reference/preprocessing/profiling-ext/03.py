
t = pd.crosstab(df["cat"], df["bin"]); chi2, p, dof, _ = st.chi2_contingency(t, correction=False)
v = np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
pb = st.pointbiserialr((df["bin"] == "yes").astype(float), df["b"])
groups = [df.loc[df["cat"] == k, "b"] for k in sorted(df["cat"].unique())]
F, pa = st.f_oneway(*groups)
ssb = sum(len(g_) * (g_.mean() - df["b"].mean())**2 for g_ in groups); sst = ((df["b"] - df["b"].mean())**2).sum()
print(json.dumps({"v": [float(v), float(p)], "pb": [float(pb[0]), float(pb[1])], "eta": [float(np.sqrt(ssb / sst)), float(pa)]}))
