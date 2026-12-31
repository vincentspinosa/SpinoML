from sklearn.impute import KNNImputer; o = KNNImputer(n_neighbors=4, weights={{v0}}).fit(df.loc[tr, ['a','b','c']]).transform(df[['a','b','c']])
out({'a': o[:,0], 'c': o[:,2]})
