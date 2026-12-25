from sklearn.preprocessing import QuantileTransformer as Q; o = Q(n_quantiles=20, output_distribution='normal').fit(df.loc[tr, ['c']]).transform(df[['c']])
out({'c': o[:,0]})
