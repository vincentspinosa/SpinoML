o = IterativeImputer(estimator=Ridge(alpha=0.5), max_iter=5, tol=0, imputation_order='ascending', initial_strategy='mean').fit(df.loc[tr, ['a','b','c','d']]).transform(df[['a','b','c','d']])
out({'a': o[:,0], 'c': o[:,2]})
