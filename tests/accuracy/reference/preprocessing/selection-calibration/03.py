from sklearn.feature_selection import RFE, RFECV, SequentialFeatureSelector as SFS, SelectFromModel
o = {}
m = RFE(LinearRegression(), n_features_to_select=2).fit(X, yr); o["rfe"] = [m.support_, m.ranking_]
m = RFE(LogisticRegression(tol=1e-10, max_iter=2000), n_features_to_select=3, step=2).fit(X, ym); o["rfe_log"] = [m.support_, m.ranking_]
m = RFECV(LinearRegression()).fit(X, yr); o["rfecv"] = [m.support_, m.ranking_, m.cv_results_["mean_test_score"], m.cv_results_["std_test_score"], m.cv_results_["n_features"], m.cv_results_["split2_test_score"]]
m = RFECV(LogisticRegression(tol=1e-10, max_iter=2000), scoring="neg_log_loss").fit(X, yb); o["rfecv_log"] = [m.support_, m.cv_results_["mean_test_score"]]
o["sfs_f"] = SFS(LinearRegression(), n_features_to_select=3).fit(X, yr).get_support()
o["sfs_b"] = SFS(LinearRegression(), n_features_to_select=2, direction="backward").fit(X, yr).get_support()
o["sfs_auto"] = SFS(LinearRegression(), n_features_to_select="auto", tol=0.01).fit(X, yr).get_support()
o["sfs_clf"] = SFS(LogisticRegression(tol=1e-10, max_iter=2000), n_features_to_select=2, scoring="balanced_accuracy").fit(X, ym).get_support()
o["sfm_lasso"] = SelectFromModel(Lasso(alpha=0.3)).fit(X, yr).get_support()
m = SelectFromModel(LogisticRegression(tol=1e-10, max_iter=2000), max_features=2).fit(X, ym); o["sfm_log"] = [m.get_support(), m.threshold_]
o["sfm_med"] = SelectFromModel(LinearRegression(), threshold="1.2*median").fit(X, yr).get_support()
out(o)
