import statsmodels.api as sm
Z = sm.add_constant(X) if d["intercept"] else X
m = (sm.WLS(y, Z, weights=w) if d["weighted"] else sm.OLS(y, Z)).fit()
ci = m.conf_int()
out({"b": m.params, "se": m.bse, "t": m.tvalues, "p": m.pvalues, "lo": ci[:,0], "hi": ci[:,1], "h0": m.HC0_se, "h1": m.HC1_se, "h2": m.HC2_se, "h3": m.HC3_se,
     "r2": m.rsquared, "ar2": m.rsquared_adj, "f": m.fvalue, "fp": m.f_pvalue, "ll": m.llf, "aic": m.aic, "bic": m.bic, "cn": m.condition_number, "dfr": m.df_resid})
