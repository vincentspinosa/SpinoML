from sklearn.covariance import EmpiricalCovariance as E; m = E().fit(df.loc[tr, ['b','d','y']]); o = m.mahalanobis(df[['b','d','y']])
out({'s': o})
