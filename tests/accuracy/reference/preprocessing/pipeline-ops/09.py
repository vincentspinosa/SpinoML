from sklearn.preprocessing import PowerTransformer as P; o = P(method='box-cox').fit(df.loc[tr, ['b']]).transform(df[['b']])
out({'b': o[:,0]})
