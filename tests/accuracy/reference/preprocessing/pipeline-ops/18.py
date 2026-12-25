from sklearn.feature_selection import VarianceThreshold as V
k = V(5).fit(df.loc[tr, ['b','c','d']]).get_support()
out({'k': k.astype(float)})
