import statsmodels.api as sm
m = sm.Logit(yb, sm.add_constant(X)).fit(disp=0, method="newton", tol=1e-12, maxiter=100)
ci = m.conf_int()
print(json.dumps({"se": m.bse.tolist(), "p": m.pvalues.tolist(), "lo": ci[:,0].tolist(), "hi": ci[:,1].tolist(), "orl": np.exp(ci[:,0]).tolist()}))
